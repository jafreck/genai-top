use std::collections::{BTreeMap, HashMap};

use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, KeyValue, any_value::Value};
use opentelemetry_proto::tonic::trace::v1::Span;
use serde_json::Value as JsonValue;

use crate::model::{
    Message, MessagePart, NormalizedSpan, SpanAttribute, SpanEvent, SpanKind, clamp_u64_to_i64,
    compute_duration_ms,
};
use crate::pricing::PricingEngine;

#[derive(Debug, Default)]
pub struct NormalizeBatchResult {
    pub spans: Vec<NormalizedSpan>,
    pub rejected_spans: i64,
}

/// Normalize and price every valid span inside an OTLP `ExportTraceServiceRequest`.
/// Rejects spans with empty or all-zero `trace_id` or `span_id`.
pub fn normalize_export_request(
    req: &ExportTraceServiceRequest,
    pricing: &PricingEngine,
    ingested_at_ns: i64,
) -> NormalizeBatchResult {
    let mut out = NormalizeBatchResult::default();

    for resource_spans in &req.resource_spans {
        let resource_attrs: &[KeyValue] = resource_spans
            .resource
            .as_ref()
            .map(|r| r.attributes.as_slice())
            .unwrap_or(&[]);

        for scope_spans in &resource_spans.scope_spans {
            let (scope_name, scope_version, scope_attrs): (&str, &str, &[KeyValue]) =
                match scope_spans.scope.as_ref() {
                    Some(s) => (&s.name, &s.version, s.attributes.as_slice()),
                    None => ("", "", &[]),
                };

            for span in &scope_spans.spans {
                match normalize_span(
                    span,
                    resource_attrs,
                    scope_name,
                    scope_version,
                    scope_attrs,
                    pricing,
                    ingested_at_ns,
                ) {
                    Some(ns) => out.spans.push(ns),
                    None => out.rejected_spans += 1,
                }
            }
        }
    }

    out
}

pub fn normalize_span(
    span: &Span,
    resource_attrs: &[KeyValue],
    scope_name: &str,
    scope_version: &str,
    scope_attrs: &[KeyValue],
    pricing: &PricingEngine,
    ingested_at_ns: i64,
) -> Option<NormalizedSpan> {
    if !is_valid_id(&span.trace_id) || !is_valid_id(&span.span_id) {
        return None;
    }

    let trace_id = hex::encode(&span.trace_id);
    let span_id = hex::encode(&span.span_id);
    let parent_span_id = if is_valid_id(&span.parent_span_id) {
        hex::encode(&span.parent_span_id)
    } else {
        String::new()
    };

    // Merge attributes: resource < scope < span (span wins on collision).
    let mut merged: HashMap<&str, &AnyValue> = HashMap::new();
    let mut res_map: HashMap<&str, &AnyValue> = HashMap::new();
    let mut stored_attrs: Vec<SpanAttribute> =
        Vec::with_capacity(resource_attrs.len() + scope_attrs.len() + span.attributes.len());

    for kv in resource_attrs {
        if let Some(val) = kv.value.as_ref() {
            merged.insert(kv.key.as_str(), val);
            res_map.insert(kv.key.as_str(), val);
            stored_attrs.push(to_span_attribute("resource", kv, val));
        }
    }
    for kv in scope_attrs {
        if let Some(val) = kv.value.as_ref() {
            merged.insert(kv.key.as_str(), val);
            stored_attrs.push(to_span_attribute("scope", kv, val));
        }
    }
    for kv in &span.attributes {
        if let Some(val) = kv.value.as_ref() {
            merged.insert(kv.key.as_str(), val);
            stored_attrs.push(to_span_attribute("span", kv, val));
        }
    }

    let service_name = get_str(&res_map, &["service.name"])
        .or_else(|| get_str(&merged, &["service.name"]))
        .unwrap_or_default();

    let start_time_ns = clamp_u64_to_i64(span.start_time_unix_nano);
    let end_time_ns = clamp_u64_to_i64(span.end_time_unix_nano);
    let duration_ms = compute_duration_ms(start_time_ns, end_time_ns);

    let (status_code, status_message) = match span.status.as_ref() {
        Some(st) => (st.code, st.message.clone()),
        None => (0, String::new()),
    };

    let openinference_kind = get_str(&merged, &["openinference.span.kind"]);
    let operation_name = get_str(
        &merged,
        &[
            "gen_ai.operation.name",
            "openinference.span.kind",
            "ai.operationId",
        ],
    )
    .or_else(|| infer_operation_from_name(&span.name));

    let request_model = get_str(
        &merged,
        &["gen_ai.request.model", "llm.model_name", "ai.model.id"],
    );
    let response_model = get_str(&merged, &["gen_ai.response.model", "ai.response.model"]);
    let effective_model = response_model.clone().or_else(|| request_model.clone());

    let provider = get_str(
        &merged,
        &[
            "gen_ai.provider.name",
            "gen_ai.system",
            "llm.provider",
            "llm.system",
            "ai.model.provider",
        ],
    )
    .or_else(|| infer_provider_from_model(effective_model.as_deref()));

    // Prefer normalized fields. Bare counters belong to Claude Code API spans only.
    let token_attr = |keys: &[&'static str], bare: &'static str| {
        let found = get_u64_with_key(&merged, keys);
        if found.1.is_none() && span.name.starts_with("claude_code.") {
            get_u64_with_key(&merged, &[bare])
        } else {
            found
        }
    };
    let (raw_input_tokens, raw_input_key) = token_attr(
        &[
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.prompt_tokens",
            "llm.token_count.prompt",
            "ai.usage.promptTokens",
            "ai.usage.inputTokens",
            "anthropic.usage.input_tokens",
        ],
        "input_tokens",
    );
    let raw_output_tokens = token_attr(
        &[
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.completion_tokens",
            "llm.token_count.completion",
            "ai.usage.completionTokens",
            "ai.usage.outputTokens",
            "anthropic.usage.output_tokens",
        ],
        "output_tokens",
    )
    .0;
    let cache_read_tokens = token_attr(
        &[
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_read_input_tokens",
            "llm.token_count.prompt_details.cache_read",
            "ai.usage.cachedInputTokens",
            "anthropic.usage.cache_read_input_tokens",
        ],
        "cache_read_tokens",
    )
    .0;
    let cache_write_1h_tokens = token_attr(
        &[
            "gen_ai.usage.cache_creation.ephemeral_1h_input_tokens",
            "anthropic.usage.cache_creation.ephemeral_1h_input_tokens",
        ],
        "cache_creation_1h_tokens",
    )
    .0;
    let cache_write_5m_tokens = token_attr(
        &[
            "gen_ai.usage.cache_creation.ephemeral_5m_input_tokens",
            "anthropic.usage.cache_creation.ephemeral_5m_input_tokens",
        ],
        "cache_creation_5m_tokens",
    )
    .0;
    let cache_write_tokens_attr = token_attr(
        &[
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.cache_creation_input_tokens",
            "gen_ai.usage.cache_write.input_tokens",
            "llm.token_count.prompt_details.cache_write",
            "anthropic.usage.cache_creation_input_tokens",
        ],
        "cache_creation_tokens",
    )
    .0;
    let cache_write_tokens =
        cache_write_tokens_attr.max(cache_write_1h_tokens.saturating_add(cache_write_5m_tokens));

    let reasoning_tokens = get_u64(
        &merged,
        &[
            "gen_ai.usage.reasoning.output_tokens",
            "gen_ai.usage.reasoning_tokens",
            "llm.token_count.completion_details.reasoning",
            "ai.usage.reasoningTokens",
        ],
    );

    // OTel input includes cached tokens, even for Anthropic. Keep the fallback
    // for older exporters whose reported input cannot contain the cache.
    let cached = cache_read_tokens.saturating_add(cache_write_tokens);
    let raw_usage = matches!(
        raw_input_key,
        Some("anthropic.usage.input_tokens" | "input_tokens")
    );
    let (input_tokens, uncached_input_tokens) = if raw_usage || raw_input_tokens < cached {
        (raw_input_tokens.saturating_add(cached), raw_input_tokens)
    } else {
        (raw_input_tokens, raw_input_tokens - cached)
    };

    let output_tokens = if raw_output_tokens < reasoning_tokens {
        raw_output_tokens.saturating_add(reasoning_tokens)
    } else {
        raw_output_tokens
    };

    let mcp_method = get_str(&merged, &["mcp.method.name"]).or_else(|| {
        if has_prefix_attr(&merged, "mcp.") {
            get_str(&merged, &["jsonrpc.method"])
        } else {
            None
        }
    });

    let tool_name = get_str(
        &merged,
        &[
            "gen_ai.tool.name",
            "tool.name",
            "ai.toolCall.name",
            "mcp.tool.name",
        ],
    );
    let tool_call_id = get_str(
        &merged,
        &["gen_ai.tool.call.id", "tool_call.id", "ai.toolCall.id"],
    );

    let agent_name = get_str(&merged, &["gen_ai.agent.name", "langgraph.node"]).or_else(|| {
        let kind_is_agent = get_str(&merged, &["traceloop.span.kind"])
            .is_some_and(|k| k.eq_ignore_ascii_case("agent"));
        if kind_is_agent {
            get_str(&merged, &["traceloop.entity.name"])
        } else {
            None
        }
    });

    let conversation_id = get_str(
        &merged,
        &["gen_ai.conversation.id", "thread.id", "langgraph.thread_id"],
    );
    let session_id = get_str(
        &merged,
        &[
            "session.id",
            "mcp.session.id",
            "claude_code.session.id",
            "gen_ai.session.id",
        ],
    );
    let parent_session_id = get_str(
        &merged,
        &[
            "gen_ai.agent.parent_session_id",
            "claude_code.parent_session_id",
            "session.parent_id",
        ],
    );
    let process_pid = get_str_or_int(&res_map, &["process.pid"])
        .or_else(|| get_str_or_int(&merged, &["process.pid"]));
    let process_parent_pid = get_str_or_int(&res_map, &["process.parent_pid"])
        .or_else(|| get_str_or_int(&merged, &["process.parent_pid"]));

    let service_tier = get_str(
        &merged,
        &[
            "gen_ai.openai.response.service_tier",
            "openai.response.service_tier",
            "gen_ai.request.service_tier",
        ],
    );
    let processing_mode = get_str(&merged, &["gen_ai.processing.mode"]);
    let speed_mode = get_str(
        &merged,
        &["gen_ai.anthropic.usage.speed", "anthropic.usage.speed"],
    );

    let finish_reasons = extract_finish_reasons(&merged);

    let span_kind = classify_span(
        operation_name.as_deref(),
        openinference_kind.as_deref(),
        mcp_method.as_deref(),
        has_prefix_attr(&merged, "mcp."),
        tool_name.as_deref(),
        effective_model.as_deref(),
        agent_name.as_deref(),
        raw_input_tokens,
        raw_output_tokens,
    );

    let events: Vec<SpanEvent> = span
        .events
        .iter()
        .enumerate()
        .map(|(i, ev)| {
            let mut ev_map = serde_json::Map::new();
            for kv in &ev.attributes {
                if let Some(val) = kv.value.as_ref() {
                    ev_map.insert(kv.key.clone(), any_value_to_json(val));
                }
            }
            SpanEvent {
                seq: i as i64,
                time_ns: clamp_u64_to_i64(ev.time_unix_nano),
                name: ev.name.clone(),
                attributes_json: serde_json::to_string(&ev_map)
                    .unwrap_or_else(|_| "{}".to_string()),
            }
        })
        .collect();

    let (input_msgs, output_msgs) = extract_messages(&merged, &span.events);
    let input_messages_json = if input_msgs.is_empty() {
        None
    } else {
        serde_json::to_string(&input_msgs).ok()
    };
    let output_messages_json = if output_msgs.is_empty() {
        None
    } else {
        serde_json::to_string(&output_msgs).ok()
    };

    let tool_arguments_json = extract_json_payload(
        &merged,
        &[
            "gen_ai.tool.call.arguments",
            "tool.parameters",
            "ai.toolCall.args",
            "mcp.tool.arguments",
            "input.value",
        ],
        matches!(span_kind, SpanKind::ToolCall | SpanKind::McpCall),
    );
    let tool_result_json = extract_json_payload(
        &merged,
        &[
            "gen_ai.tool.call.result",
            "ai.toolCall.result",
            "mcp.tool.result",
            "output.value",
        ],
        matches!(span_kind, SpanKind::ToolCall | SpanKind::McpCall),
    );

    let mut normalized = NormalizedSpan {
        trace_id,
        span_id,
        parent_span_id,
        name: span.name.clone(),
        otel_kind: span.kind,
        status_code,
        status_message,
        start_time_ns,
        end_time_ns,
        duration_ms,
        service_name,
        scope_name: scope_name.to_string(),
        scope_version: scope_version.to_string(),
        span_kind,
        operation_name,
        provider,
        request_model,
        response_model,
        effective_model,
        agent_name,
        tool_name,
        tool_call_id,
        mcp_method,
        conversation_id,
        session_id,
        parent_session_id,
        process_pid,
        process_parent_pid,
        finish_reasons,
        service_tier,
        processing_mode,
        speed_mode,
        input_tokens,
        uncached_input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        cache_write_1h_tokens,
        reasoning_tokens,
        cost: Default::default(),
        input_messages_json,
        output_messages_json,
        tool_arguments_json,
        tool_result_json,
        stitched_parent_trace_id: None,
        stitched_parent_span_id: None,
        stitch_reason: None,
        stitch_confidence: None,
        ingested_at_ns,
        events,
        attributes: stored_attrs,
    };

    normalized.cost = pricing.price_span(&normalized);
    Some(normalized)
}

#[allow(clippy::too_many_arguments)]
fn classify_span(
    operation_name: Option<&str>,
    openinference_kind: Option<&str>,
    mcp_method: Option<&str>,
    has_mcp_attr: bool,
    tool_name: Option<&str>,
    effective_model: Option<&str>,
    agent_name: Option<&str>,
    raw_input_tokens: u64,
    raw_output_tokens: u64,
) -> SpanKind {
    let op_lower = operation_name.map(|s| s.to_ascii_lowercase());
    let oi_upper = openinference_kind.map(|s| s.to_ascii_uppercase());

    // 1. McpCall
    if mcp_method.is_some()
        || has_mcp_attr
        || matches!(
            op_lower.as_deref(),
            Some("mcp" | "mcp.call" | "tools/call" | "resources/read" | "prompts/get")
        )
    {
        return SpanKind::McpCall;
    }

    // 2. Embedding
    if matches!(op_lower.as_deref(), Some("embeddings" | "embedding"))
        || oi_upper.as_deref() == Some("EMBEDDING")
    {
        return SpanKind::Embedding;
    }

    // 3. ToolCall
    if matches!(op_lower.as_deref(), Some("execute_tool" | "tool"))
        || oi_upper.as_deref() == Some("TOOL")
        || (tool_name.is_some() && effective_model.is_none())
    {
        return SpanKind::ToolCall;
    }

    // 4. LlmChat
    if matches!(
        op_lower.as_deref(),
        Some("chat" | "text_completion" | "generate_content" | "responses" | "llm")
    ) || oi_upper.as_deref() == Some("LLM")
        || effective_model.is_some()
        || raw_input_tokens > 0
        || raw_output_tokens > 0
    {
        return SpanKind::LlmChat;
    }

    // 5. Agent
    if matches!(
        op_lower.as_deref(),
        Some("invoke_agent" | "create_agent" | "agent" | "workflow")
    ) || matches!(oi_upper.as_deref(), Some("AGENT" | "CHAIN"))
        || agent_name.is_some()
    {
        return SpanKind::Agent;
    }

    // 6. Other
    SpanKind::Other
}

fn is_valid_id(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().any(|&b| b != 0)
}

fn has_prefix_attr(map: &HashMap<&str, &AnyValue>, prefix: &str) -> bool {
    map.keys().any(|k| k.starts_with(prefix))
}

fn get_str(map: &HashMap<&str, &AnyValue>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(val) = map.get(k)
            && let Some(s) = any_value_as_non_empty_string(val)
        {
            return Some(s);
        }
    }
    None
}

fn get_str_or_int(map: &HashMap<&str, &AnyValue>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(val) = map.get(k) {
            match val.value.as_ref() {
                Some(Value::StringValue(s)) if !s.trim().is_empty() => return Some(s.clone()),
                Some(Value::IntValue(i)) => return Some(i.to_string()),
                _ => {}
            }
        }
    }
    None
}

fn get_u64(map: &HashMap<&str, &AnyValue>, keys: &[&str]) -> u64 {
    get_u64_with_key(map, keys).0
}

fn get_u64_with_key<'a>(
    map: &HashMap<&str, &AnyValue>,
    keys: &[&'a str],
) -> (u64, Option<&'a str>) {
    for &k in keys {
        if let Some(val) = map.get(k)
            && let Some(n) = any_value_as_u64(val)
        {
            return (n, Some(k));
        }
    }
    (0, None)
}

fn any_value_as_non_empty_string(val: &AnyValue) -> Option<String> {
    match val.value.as_ref()? {
        Value::StringValue(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn any_value_as_u64(val: &AnyValue) -> Option<u64> {
    match val.value.as_ref()? {
        Value::IntValue(i) => Some((*i).max(0) as u64),
        Value::DoubleValue(d) if d.is_finite() => Some((*d).max(0.0).round() as u64),
        Value::StringValue(s) => s.trim().parse::<i64>().ok().map(|i| i.max(0) as u64),
        _ => None,
    }
}

fn infer_operation_from_name(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("chat ") || lower == "chat" {
        Some("chat".to_string())
    } else if lower.starts_with("execute_tool ") || lower == "execute_tool" {
        Some("execute_tool".to_string())
    } else if lower.starts_with("invoke_agent ") || lower == "invoke_agent" {
        Some("invoke_agent".to_string())
    } else if lower.starts_with("embeddings ") || lower == "embeddings" {
        Some("embeddings".to_string())
    } else if lower.starts_with("tools/call") || lower.starts_with("mcp.") {
        Some("mcp.call".to_string())
    } else {
        None
    }
}

fn infer_provider_from_model(model: Option<&str>) -> Option<String> {
    let model = model?;
    if let Some((prefix, _)) = model.split_once('/')
        && !prefix.is_empty()
    {
        return Some(prefix.to_string());
    }
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("claude") {
        Some("anthropic".to_string())
    } else if lower.starts_with("gpt-")
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("text-embedding-")
    {
        Some("openai".to_string())
    } else if lower.starts_with("gemini") {
        Some("google".to_string())
    } else if lower.starts_with("deepseek") {
        Some("deepseek".to_string())
    } else if lower.starts_with("grok") {
        Some("x-ai".to_string())
    } else if lower.starts_with("mistral") || lower.starts_with("codestral") {
        Some("mistral".to_string())
    } else {
        None
    }
}

fn extract_finish_reasons(merged: &HashMap<&str, &AnyValue>) -> Vec<String> {
    if let Some(val) = merged.get("gen_ai.response.finish_reasons") {
        match val.value.as_ref() {
            Some(Value::ArrayValue(arr)) => {
                return arr
                    .values
                    .iter()
                    .filter_map(any_value_as_non_empty_string)
                    .collect();
            }
            Some(Value::StringValue(s)) if !s.trim().is_empty() => {
                if let Ok(vec) = serde_json::from_str::<Vec<String>>(s) {
                    return vec;
                }
                return vec![s.clone()];
            }
            _ => {}
        }
    }
    if let Some(s) = get_str(merged, &["ai.response.finishReason"]) {
        return vec![s];
    }
    Vec::new()
}

fn extract_json_payload(
    merged: &HashMap<&str, &AnyValue>,
    keys: &[&str],
    allow_generic_io: bool,
) -> Option<String> {
    for &k in keys {
        if (k == "input.value" || k == "output.value") && !allow_generic_io {
            continue;
        }
        if let Some(val) = merged.get(k) {
            match val.value.as_ref() {
                Some(Value::StringValue(s)) if !s.trim().is_empty() => return Some(s.clone()),
                Some(_) => {
                    let j = any_value_to_json(val);
                    if !j.is_null() {
                        return serde_json::to_string(&j).ok();
                    }
                }
                None => {}
            }
        }
    }
    None
}

fn extract_messages(
    merged: &HashMap<&str, &AnyValue>,
    events: &[opentelemetry_proto::tonic::trace::v1::span::Event],
) -> (Vec<Message>, Vec<Message>) {
    let mut input_msgs = Vec::new();
    let mut output_msgs = Vec::new();

    // 1. 2026 OTel GenAI semconv: system_instructions, input.messages, output.messages.
    if let Some(val) = merged.get("gen_ai.system_instructions") {
        let j = any_value_parse_json(val);
        append_system_instructions(&j, &mut input_msgs);
    }
    if let Some(val) = merged.get("gen_ai.input.messages") {
        let j = any_value_parse_json(val);
        input_msgs.extend(parse_message_list(&j, "user"));
    }
    if let Some(val) = merged.get("gen_ai.output.messages") {
        let j = any_value_parse_json(val);
        output_msgs.extend(parse_message_list(&j, "assistant"));
    }

    // 2. Legacy indexed OTel attributes: gen_ai.prompt.{i}.* and gen_ai.completion.{i}.*
    if input_msgs.is_empty() {
        input_msgs.extend(extract_indexed_messages(merged, "gen_ai.prompt.", "user"));
    }
    if output_msgs.is_empty() {
        output_msgs.extend(extract_indexed_messages(
            merged,
            "gen_ai.completion.",
            "assistant",
        ));
    }

    // 3. OpenInference indexed messages: llm.input_messages.{i}.message.*
    if input_msgs.is_empty() {
        input_msgs.extend(extract_openinference_messages(
            merged,
            "llm.input_messages.",
            "user",
        ));
    }
    if output_msgs.is_empty() {
        output_msgs.extend(extract_openinference_messages(
            merged,
            "llm.output_messages.",
            "assistant",
        ));
    }

    // 4. Vercel AI SDK attributes
    if input_msgs.is_empty() {
        if let Some(val) = merged.get("ai.prompt.messages") {
            let j = any_value_parse_json(val);
            input_msgs.extend(parse_message_list(&j, "user"));
        } else if let Some(s) = get_str(merged, &["ai.prompt"]) {
            if let Ok(j) = serde_json::from_str::<JsonValue>(&s) {
                if let Some(msgs) = j.get("messages") {
                    input_msgs.extend(parse_message_list(msgs, "user"));
                } else if let Some(prompt) = j.get("prompt").and_then(|v| v.as_str()) {
                    input_msgs.push(Message {
                        role: "user".to_string(),
                        parts: vec![MessagePart::Text {
                            text: prompt.to_string(),
                        }],
                    });
                } else {
                    input_msgs.push(Message {
                        role: "user".to_string(),
                        parts: vec![MessagePart::Text { text: s }],
                    });
                }
            } else {
                input_msgs.push(Message {
                    role: "user".to_string(),
                    parts: vec![MessagePart::Text { text: s }],
                });
            }
        }
    }
    if output_msgs.is_empty() {
        let mut parts = Vec::new();
        if let Some(reasoning) = get_str(merged, &["ai.response.reasoning"]) {
            parts.push(MessagePart::Thinking { text: reasoning });
        }
        if let Some(text) = get_str(merged, &["ai.response.text"]) {
            parts.push(MessagePart::Text { text });
        }
        if let Some(val) = merged.get("ai.response.toolCalls") {
            let j = any_value_parse_json(val);
            append_tool_calls_from_json(&j, &mut parts);
        }
        if !parts.is_empty() {
            output_msgs.push(Message {
                role: "assistant".to_string(),
                parts,
            });
        }
    }

    // 5. OTel GenAI span events
    for ev in events {
        let ev_attrs: HashMap<&str, &AnyValue> = ev
            .attributes
            .iter()
            .filter_map(|kv| kv.value.as_ref().map(|v| (kv.key.as_str(), v)))
            .collect();

        match ev.name.as_str() {
            "gen_ai.system.message" => {
                if let Some(msg) = event_to_message(&ev_attrs, "system") {
                    input_msgs.push(msg);
                }
            }
            "gen_ai.user.message" | "gen_ai.content.prompt" => {
                if let Some(msg) = event_to_message(&ev_attrs, "user") {
                    input_msgs.push(msg);
                }
            }
            "gen_ai.tool.message" => {
                if let Some(msg) = event_to_message(&ev_attrs, "tool") {
                    input_msgs.push(msg);
                }
            }
            "gen_ai.assistant.message" | "gen_ai.choice" | "gen_ai.content.completion" => {
                if let Some(msg) = event_to_message(&ev_attrs, "assistant") {
                    output_msgs.push(msg);
                }
            }
            _ => {}
        }
    }

    (input_msgs, output_msgs)
}

fn event_to_message(attrs: &HashMap<&str, &AnyValue>, default_role: &str) -> Option<Message> {
    let role = get_str(attrs, &["role"]).unwrap_or_else(|| default_role.to_string());
    let mut parts = Vec::new();
    if let Some(thinking) = get_str(attrs, &["reasoning", "thinking"]) {
        parts.push(MessagePart::Thinking { text: thinking });
    }
    if let Some(content) = get_str(attrs, &["content", "gen_ai.prompt", "gen_ai.completion"]) {
        if role == "tool" {
            parts.push(MessagePart::ToolResult {
                id: get_str(attrs, &["id", "tool_call_id"]),
                name: get_str(attrs, &["name"]),
                content,
                is_error: false,
            });
        } else {
            parts.push(MessagePart::Text { text: content });
        }
    }
    if let Some(val) = attrs.get("message") {
        let j = any_value_parse_json(val);
        if let Some(msg) = parse_single_message(&j, default_role) {
            return Some(msg);
        }
    }
    if let Some(val) = attrs.get("tool_calls") {
        let j = any_value_parse_json(val);
        append_tool_calls_from_json(&j, &mut parts);
    }
    if parts.is_empty() {
        None
    } else {
        Some(Message { role, parts })
    }
}

fn extract_indexed_messages(
    merged: &HashMap<&str, &AnyValue>,
    prefix: &str,
    default_role: &str,
) -> Vec<Message> {
    let mut by_idx: BTreeMap<usize, HashMap<&str, &AnyValue>> = BTreeMap::new();
    for (&k, &v) in merged {
        if let Some(rest) = k.strip_prefix(prefix)
            && let Some((idx_str, field)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            by_idx.entry(idx).or_default().insert(field, v);
        }
    }
    let mut out = Vec::new();
    for fields in by_idx.into_values() {
        let role = get_str(&fields, &["role"]).unwrap_or_else(|| default_role.to_string());
        let mut parts = Vec::new();
        if let Some(thinking) = get_str(&fields, &["reasoning", "thinking"]) {
            parts.push(MessagePart::Thinking { text: thinking });
        }
        if let Some(content) = get_str(&fields, &["content"]) {
            if role == "tool" {
                parts.push(MessagePart::ToolResult {
                    id: get_str(&fields, &["tool_call_id", "id"]),
                    name: get_str(&fields, &["name"]),
                    content,
                    is_error: false,
                });
            } else {
                parts.push(MessagePart::Text { text: content });
            }
        }
        if let Some(val) = fields.get("tool_calls") {
            let j = any_value_parse_json(val);
            append_tool_calls_from_json(&j, &mut parts);
        }
        // Also handle indexed tool_calls.{j}.name / arguments
        let mut tc_by_idx: BTreeMap<usize, HashMap<&str, &AnyValue>> = BTreeMap::new();
        for (&fk, &fv) in &fields {
            if let Some(rest) = fk.strip_prefix("tool_calls.")
                && let Some((tc_idx_s, tc_field)) = rest.split_once('.')
                && let Ok(tc_idx) = tc_idx_s.parse::<usize>()
            {
                tc_by_idx.entry(tc_idx).or_default().insert(tc_field, fv);
            }
        }
        for tc_fields in tc_by_idx.into_values() {
            if let Some(name) = get_str(&tc_fields, &["name", "function.name"]) {
                parts.push(MessagePart::ToolCall {
                    id: get_str(&tc_fields, &["id"]),
                    name,
                    arguments: get_str(&tc_fields, &["arguments", "function.arguments"]),
                });
            }
        }
        if !parts.is_empty() {
            out.push(Message { role, parts });
        }
    }
    out
}

fn extract_openinference_messages(
    merged: &HashMap<&str, &AnyValue>,
    prefix: &str,
    default_role: &str,
) -> Vec<Message> {
    let mut by_idx: BTreeMap<usize, HashMap<&str, &AnyValue>> = BTreeMap::new();
    for (&k, &v) in merged {
        if let Some(rest) = k.strip_prefix(prefix)
            && let Some((idx_str, tail)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            let field = tail.strip_prefix("message.").unwrap_or(tail);
            by_idx.entry(idx).or_default().insert(field, v);
        }
    }
    let mut out = Vec::new();
    for fields in by_idx.into_values() {
        let role = get_str(&fields, &["role"]).unwrap_or_else(|| default_role.to_string());
        let mut parts = Vec::new();
        if let Some(content) = get_str(&fields, &["content"]) {
            parts.push(MessagePart::Text { text: content });
        }
        let mut tc_by_idx: BTreeMap<usize, HashMap<&str, &AnyValue>> = BTreeMap::new();
        for (&fk, &fv) in &fields {
            if let Some(rest) = fk.strip_prefix("tool_calls.")
                && let Some((tc_idx_s, tc_field)) = rest.split_once('.')
                && let Ok(tc_idx) = tc_idx_s.parse::<usize>()
            {
                tc_by_idx.entry(tc_idx).or_default().insert(tc_field, fv);
            }
        }
        for tc_fields in tc_by_idx.into_values() {
            if let Some(name) = get_str(&tc_fields, &["tool_call.function.name", "function.name"]) {
                parts.push(MessagePart::ToolCall {
                    id: get_str(&tc_fields, &["tool_call.id", "id"]),
                    name,
                    arguments: get_str(
                        &tc_fields,
                        &["tool_call.function.arguments", "function.arguments"],
                    ),
                });
            }
        }
        if !parts.is_empty() {
            out.push(Message { role, parts });
        }
    }
    out
}

fn append_system_instructions(val: &JsonValue, out: &mut Vec<Message>) {
    match val {
        JsonValue::String(s) if !s.trim().is_empty() => out.push(Message {
            role: "system".to_string(),
            parts: vec![MessagePart::Text { text: s.clone() }],
        }),
        JsonValue::Array(arr) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(text) = item
                    .get("content")
                    .or_else(|| item.get("text"))
                    .and_then(|v| v.as_str())
                {
                    parts.push(MessagePart::Text {
                        text: text.to_string(),
                    });
                } else if let Some(s) = item.as_str() {
                    parts.push(MessagePart::Text {
                        text: s.to_string(),
                    });
                }
            }
            if !parts.is_empty() {
                out.push(Message {
                    role: "system".to_string(),
                    parts,
                });
            }
        }
        _ => {}
    }
}

fn parse_message_list(val: &JsonValue, default_role: &str) -> Vec<Message> {
    match val {
        JsonValue::Array(arr) => arr
            .iter()
            .filter_map(|item| parse_single_message(item, default_role))
            .collect(),
        JsonValue::Object(_) => parse_single_message(val, default_role)
            .into_iter()
            .collect(),
        JsonValue::String(s) if !s.trim().is_empty() => vec![Message {
            role: default_role.to_string(),
            parts: vec![MessagePart::Text { text: s.clone() }],
        }],
        _ => Vec::new(),
    }
}

fn parse_single_message(val: &JsonValue, default_role: &str) -> Option<Message> {
    let obj = val.as_object()?;
    let role = obj
        .get("role")
        .and_then(|v| v.as_str())
        .unwrap_or(default_role)
        .to_string();
    let mut parts = Vec::new();

    if let Some(raw_parts) = obj.get("parts").and_then(|v| v.as_array()) {
        for p in raw_parts {
            if let Some(part) = parse_message_part(p) {
                parts.push(part);
            }
        }
    }
    if let Some(content) = obj.get("content") {
        match content {
            JsonValue::String(s) if !s.is_empty() => {
                if role == "tool" {
                    parts.push(MessagePart::ToolResult {
                        id: obj
                            .get("tool_call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        name: obj.get("name").and_then(|v| v.as_str()).map(str::to_string),
                        content: s.clone(),
                        is_error: false,
                    });
                } else {
                    parts.push(MessagePart::Text { text: s.clone() });
                }
            }
            JsonValue::Array(arr) => {
                for p in arr {
                    if let Some(part) = parse_message_part(p) {
                        parts.push(part);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(tc) = obj.get("tool_calls") {
        append_tool_calls_from_json(tc, &mut parts);
    }

    if parts.is_empty() {
        None
    } else {
        Some(Message { role, parts })
    }
}

fn parse_message_part(p: &JsonValue) -> Option<MessagePart> {
    let obj = p.as_object()?;
    let kind = obj.get("type").and_then(|v| v.as_str()).unwrap_or("text");
    match kind {
        "thinking" | "reasoning" => {
            let text = obj
                .get("content")
                .or_else(|| obj.get("text"))
                .or_else(|| obj.get("thinking"))
                .and_then(|v| v.as_str())?;
            Some(MessagePart::Thinking {
                text: text.to_string(),
            })
        }
        "tool_call" | "tool_use" => {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let id = obj.get("id").and_then(|v| v.as_str()).map(str::to_string);
            let arguments = obj
                .get("arguments")
                .or_else(|| obj.get("input"))
                .map(json_value_to_compact_string);
            Some(MessagePart::ToolCall {
                id,
                name,
                arguments,
            })
        }
        "tool_call_response" | "tool_result" => {
            let id = obj
                .get("id")
                .or_else(|| obj.get("tool_use_id"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let name = obj.get("name").and_then(|v| v.as_str()).map(str::to_string);
            let content = obj
                .get("response")
                .or_else(|| obj.get("result"))
                .or_else(|| obj.get("content"))
                .map(json_value_to_compact_string)
                .unwrap_or_default();
            let is_error = obj
                .get("is_error")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Some(MessagePart::ToolResult {
                id,
                name,
                content,
                is_error,
            })
        }
        _ => {
            let text = obj
                .get("content")
                .or_else(|| obj.get("text"))
                .and_then(|v| v.as_str())?;
            Some(MessagePart::Text {
                text: text.to_string(),
            })
        }
    }
}

fn append_tool_calls_from_json(val: &JsonValue, parts: &mut Vec<MessagePart>) {
    if let Some(arr) = val.as_array() {
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let id = obj
                .get("id")
                .or_else(|| obj.get("toolCallId"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let func = obj.get("function").and_then(|v| v.as_object());
            let name = obj
                .get("name")
                .or_else(|| obj.get("toolName"))
                .or_else(|| func.and_then(|f| f.get("name")))
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let arguments = obj
                .get("arguments")
                .or_else(|| obj.get("args"))
                .or_else(|| func.and_then(|f| f.get("arguments")))
                .map(json_value_to_compact_string);
            parts.push(MessagePart::ToolCall {
                id,
                name,
                arguments,
            });
        }
    }
}

fn json_value_to_compact_string(v: &JsonValue) -> String {
    match v {
        JsonValue::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn any_value_parse_json(val: &AnyValue) -> JsonValue {
    match val.value.as_ref() {
        Some(Value::StringValue(s)) => {
            serde_json::from_str::<JsonValue>(s).unwrap_or_else(|_| JsonValue::String(s.clone()))
        }
        _ => any_value_to_json(val),
    }
}

pub fn any_value_to_json(val: &AnyValue) -> JsonValue {
    match val.value.as_ref() {
        Some(Value::StringValue(s)) => JsonValue::String(s.clone()),
        Some(Value::BoolValue(b)) => JsonValue::Bool(*b),
        Some(Value::IntValue(i)) => JsonValue::Number((*i).into()),
        Some(Value::DoubleValue(d)) => serde_json::Number::from_f64(*d)
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
        Some(Value::ArrayValue(arr)) => {
            JsonValue::Array(arr.values.iter().map(any_value_to_json).collect())
        }
        Some(Value::KvlistValue(kv)) => {
            let mut map = serde_json::Map::new();
            for item in &kv.values {
                if let Some(v) = item.value.as_ref() {
                    map.insert(item.key.clone(), any_value_to_json(v));
                }
            }
            JsonValue::Object(map)
        }
        Some(Value::BytesValue(b)) => JsonValue::String(hex::encode(b)),
        Some(Value::StringValueStrindex(idx)) => JsonValue::Number((*idx).into()),
        None => JsonValue::Null,
    }
}

fn to_span_attribute(scope: &str, kv: &KeyValue, val: &AnyValue) -> SpanAttribute {
    let (value_type, value_text) = match val.value.as_ref() {
        Some(Value::StringValue(s)) => ("string", s.clone()),
        Some(Value::IntValue(i)) => ("int", i.to_string()),
        Some(Value::DoubleValue(d)) => ("double", d.to_string()),
        Some(Value::BoolValue(b)) => ("bool", b.to_string()),
        Some(Value::BytesValue(b)) => ("bytes", hex::encode(b)),
        Some(Value::ArrayValue(_)) | Some(Value::KvlistValue(_)) => (
            "json",
            serde_json::to_string(&any_value_to_json(val)).unwrap_or_default(),
        ),
        Some(Value::StringValueStrindex(idx)) => ("int", idx.to_string()),
        None => ("string", String::new()),
    };
    SpanAttribute {
        scope: scope.to_string(),
        key: kv.key.clone(),
        value_type: value_type.to_string(),
        value_text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opentelemetry_proto::tonic::common::v1::KeyValue;
    use opentelemetry_proto::tonic::trace::v1::span::Event;

    fn kv_str(k: &str, v: &str) -> KeyValue {
        KeyValue {
            key: k.to_string(),
            value: Some(AnyValue {
                value: Some(Value::StringValue(v.to_string())),
            }),
            ..Default::default()
        }
    }

    fn kv_int(k: &str, v: i64) -> KeyValue {
        KeyValue {
            key: k.to_string(),
            value: Some(AnyValue {
                value: Some(Value::IntValue(v)),
            }),
            ..Default::default()
        }
    }

    fn base_span(name: &str, attrs: Vec<KeyValue>) -> Span {
        Span {
            trace_id: vec![1; 16],
            span_id: vec![2; 8],
            parent_span_id: vec![0; 8], // all-zero should normalize to ""
            name: name.to_string(),
            start_time_unix_nano: 1_770_000_000_000_000_000,
            end_time_unix_nano: 1_770_000_000_500_000_000,
            attributes: attrs,
            ..Default::default()
        }
    }

    #[test]
    fn normalizes_2026_otel_anthropic_inclusive_accounting() {
        let engine = PricingEngine::new();
        // The OTel total already includes cache reads and writes.
        let span = base_span(
            "chat claude-sonnet-4-5",
            vec![
                kv_str("gen_ai.operation.name", "chat"),
                kv_str("gen_ai.provider.name", "anthropic"),
                kv_str("gen_ai.request.model", "claude-sonnet-4-5"),
                kv_int("gen_ai.usage.input_tokens", 10_000),
                kv_int("gen_ai.usage.cache_read.input_tokens", 4_000),
                kv_int("gen_ai.usage.cache_creation.input_tokens", 2_000),
                kv_int("gen_ai.usage.output_tokens", 500),
                kv_str(
                    "gen_ai.input.messages",
                    r#"[{"role":"user","parts":[{"type":"text","content":"hello"}]}]"#,
                ),
                kv_str(
                    "gen_ai.output.messages",
                    r#"[{"role":"assistant","parts":[{"type":"thinking","content":"hmm"},{"type":"text","content":"hi"}]}]"#,
                ),
            ],
        );

        let ns = normalize_span(
            &span,
            &[kv_str("service.name", "claude-code")],
            "scope",
            "1.0",
            &[],
            &engine,
            100,
        )
        .expect("valid span");

        assert_eq!(ns.parent_span_id, "");
        assert_eq!(ns.span_kind, SpanKind::LlmChat);
        assert_eq!(ns.uncached_input_tokens, 4_000);
        assert_eq!(ns.input_tokens, 10_000);
        assert_eq!(ns.cache_read_tokens, 4_000);
        assert_eq!(ns.cache_write_tokens, 2_000);
        assert_eq!(ns.output_tokens, 500);
        assert_eq!(ns.input_messages().len(), 1);
        assert_eq!(ns.output_messages()[0].parts.len(), 2);
    }

    #[test]
    fn distinguishes_total_input_from_uncached_input() {
        let engine = PricingEngine::new();
        for (key, input, total, uncached) in [
            ("gen_ai.usage.input_tokens", 20_000, 20_000, 3_000),
            ("gen_ai.usage.input_tokens", 17_000, 17_000, 0),
            ("gen_ai.usage.input_tokens", 3_000, 20_000, 3_000),
            ("anthropic.usage.input_tokens", 20_000, 37_000, 20_000),
        ] {
            let span = base_span(
                "chat",
                vec![
                    kv_str("gen_ai.provider.name", "anthropic"),
                    kv_int(key, input),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 12_000),
                    kv_int("gen_ai.usage.cache_creation.input_tokens", 5_000),
                ],
            );
            let ns = normalize_span(&span, &[], "", "", &[], &engine, 100).unwrap();
            assert_eq!(
                (ns.input_tokens, ns.uncached_input_tokens),
                (total, uncached),
                "{key} = {input}"
            );
        }
    }

    #[test]
    fn scopes_bare_counts_to_claude_code_and_prefers_standard_attributes() {
        let engine = PricingEngine::new();
        let mut span = base_span(
            "claude_code.api_request",
            vec![
                kv_int("input_tokens", 10_000),
                kv_int("output_tokens", 50),
                kv_int("cache_read_tokens", 4_000),
                kv_int("cache_creation_tokens", 2_000),
            ],
        );
        let normalize = |s: &Span| normalize_span(s, &[], "", "", &[], &engine, 100).unwrap();
        let ns = normalize(&span);
        assert_eq!(
            (ns.input_tokens, ns.uncached_input_tokens),
            (16_000, 10_000)
        );
        assert_eq!(ns.output_tokens, 50);

        span.attributes
            .push(kv_int("gen_ai.usage.input_tokens", 10_000));
        let ns = normalize(&span);
        assert_eq!((ns.input_tokens, ns.uncached_input_tokens), (10_000, 4_000));

        span.name = "other.api_request".into();
        span.attributes.pop();
        let ns = normalize(&span);
        assert_eq!((ns.input_tokens, ns.output_tokens), (0, 0));
    }

    #[test]
    fn normalizes_legacy_indexed_and_events() {
        let engine = PricingEngine::new();
        let mut span = base_span(
            "openai.chat",
            vec![
                kv_str("gen_ai.system", "openai"),
                kv_str("gen_ai.request.model", "gpt-4o"),
                kv_int("gen_ai.usage.prompt_tokens", 1_000),
                kv_int("gen_ai.usage.cache_read_input_tokens", 600),
                kv_int("gen_ai.usage.completion_tokens", 200),
                kv_str("gen_ai.prompt.0.role", "system"),
                kv_str("gen_ai.prompt.0.content", "You are helpful."),
                kv_str("gen_ai.prompt.1.role", "user"),
                kv_str("gen_ai.prompt.1.content", "Ping"),
            ],
        );
        span.events.push(Event {
            time_unix_nano: 1_770_000_000_400_000_000,
            name: "gen_ai.assistant.message".to_string(),
            attributes: vec![kv_str("content", "Pong")],
            ..Default::default()
        });

        let ns = normalize_span(&span, &[], "", "", &[], &engine, 100).unwrap();
        assert_eq!(ns.input_tokens, 1_000); // inclusive OpenAI
        assert_eq!(ns.uncached_input_tokens, 400);
        assert_eq!(ns.input_messages().len(), 2);
        assert_eq!(ns.output_messages().len(), 1);
    }

    #[test]
    fn normalizes_openinference_and_vercel_and_mcp_precedence() {
        let engine = PricingEngine::new();

        // OpenInference explicitly inclusive even for Claude model
        let oi = base_span(
            "ChatAnthropic",
            vec![
                kv_str("openinference.span.kind", "LLM"),
                kv_str("llm.model_name", "claude-sonnet-4-5"),
                kv_int("llm.token_count.prompt", 10_000),
                kv_int("llm.token_count.prompt_details.cache_read", 4_000),
                kv_int("llm.token_count.completion", 300),
                kv_str("llm.input_messages.0.message.role", "user"),
                kv_str("llm.input_messages.0.message.content", "Hi OI"),
            ],
        );
        let ns_oi = normalize_span(&oi, &[], "", "", &[], &engine, 100).unwrap();
        assert_eq!(ns_oi.span_kind, SpanKind::LlmChat);
        assert_eq!(ns_oi.input_tokens, 10_000);
        assert_eq!(ns_oi.uncached_input_tokens, 6_000);
        assert_eq!(ns_oi.input_messages().len(), 1);

        // Vercel AI SDK tool call
        let vercel = base_span(
            "ai.toolCall",
            vec![
                kv_str("ai.toolCall.name", "read_file"),
                kv_str("ai.toolCall.id", "tc_1"),
                kv_str("ai.toolCall.args", r#"{"path":"README.md"}"#),
                kv_str("ai.toolCall.result", r#"{"ok":true}"#),
            ],
        );
        let ns_v = normalize_span(&vercel, &[], "", "", &[], &engine, 100).unwrap();
        assert_eq!(ns_v.span_kind, SpanKind::ToolCall);
        assert_eq!(ns_v.tool_name.as_deref(), Some("read_file"));
        assert!(ns_v.tool_arguments_json.is_some());

        // MCP takes precedence over ToolCall
        let mcp = base_span(
            "tools/call",
            vec![
                kv_str("gen_ai.operation.name", "execute_tool"),
                kv_str("gen_ai.tool.name", "search_code"),
                kv_str("mcp.method.name", "tools/call"),
            ],
        );
        let ns_m = normalize_span(&mcp, &[], "", "", &[], &engine, 100).unwrap();
        assert_eq!(ns_m.span_kind, SpanKind::McpCall);
    }

    #[test]
    fn rejects_empty_or_all_zero_ids() {
        let engine = PricingEngine::new();
        let bad = Span {
            trace_id: vec![0; 16],
            span_id: vec![1; 8],
            ..Default::default()
        };
        assert!(normalize_span(&bad, &[], "", "", &[], &engine, 0).is_none());
    }
}
