use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{
    AnyValue, ArrayValue, InstrumentationScope, KeyValue, any_value::Value,
};
use opentelemetry_proto::tonic::resource::v1::Resource;
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, ScopeSpans, Span, Status, span::Event};
use prost::Message as ProstMessage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::error::{AppError, Result};
use crate::model::NormalizedSpan;
use crate::normalize::normalize_export_request;
use crate::pricing::PricingEngine;
use crate::store::write::current_time_ns;

/// Generates realistic multi-turn OTLP trace batches including:
/// 1. A `claude-code` agent session with Anthropic prompt caching, tool calls, MCP search,
///    and a separate orphaned `claude -p` subagent trace that triggers automatic stitching.
/// 2. A `pr-reviewer` OpenAI (`gpt-4o` + `gpt-4o-mini`) multi-turn trace.
/// 3. A `support-rag` pipeline with embeddings, an MCP timeout error, and graceful fallback.
pub fn generate_demo_requests() -> Vec<ExportTraceServiceRequest> {
    let base_ns = current_time_ns()
        .saturating_sub(30_000_000_000)
        .max(1_770_000_000_000_000_000) as u64;
    let ms = 1_000_000u64;

    // --- Batch 1: Claude Code main trace + orphaned subagent trace ---
    let t1_id = hex_bytes("a1b2c3d4e5f60708090a0b0c0d0e0f10");
    let t1_root = hex_bytes("1000000000000001");
    let t1_llm1 = hex_bytes("1000000000000002");
    let t1_tool_read = hex_bytes("1000000000000003");
    let t1_mcp_search = hex_bytes("1000000000000004");
    let t1_tool_agent = hex_bytes("1000000000000005");
    let t1_llm2 = hex_bytes("1000000000000006");

    let session_id = "sess-claude-code-demo-01";

    let batch1_main = make_request(
        "claude-code",
        "claude-code-otel",
        "1.4.0",
        vec![
            kv_str("session.id", session_id),
            kv_int("process.pid", 42100),
        ],
        vec![
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_root.clone(),
                parent_span_id: vec![],
                name: "invoke_agent claude-code".into(),
                kind: 1,
                start_time_unix_nano: base_ns,
                end_time_unix_nano: base_ns + 5_200 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "invoke_agent"),
                    kv_str("gen_ai.agent.name", "claude-code"),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_llm1.clone(),
                parent_span_id: t1_root.clone(),
                name: "chat claude-sonnet-4-5".into(),
                kind: 3,
                start_time_unix_nano: base_ns + 50 * ms,
                end_time_unix_nano: base_ns + 950 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "anthropic"),
                    kv_str("gen_ai.request.model", "claude-sonnet-4-5"),
                    kv_str("gen_ai.response.model", "claude-sonnet-4-5"),
                    kv_int("gen_ai.usage.input_tokens", 15_650),
                    kv_int("gen_ai.usage.cache_creation.input_tokens", 14_200),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 0),
                    kv_int("gen_ai.usage.output_tokens", 480),
                    kv_int("gen_ai.usage.reasoning.output_tokens", 180),
                    kv_str("session.id", session_id),
                    kv_str_arr("gen_ai.response.finish_reasons", &["tool_use"]),
                    kv_str(
                        "gen_ai.system_instructions",
                        "You are Claude Code, an expert Rust software engineering agent.",
                    ),
                    kv_str(
                        "gen_ai.input.messages",
                        r#"[{"role":"user","parts":[{"type":"text","content":"Audit SQLite WAL pruning and run the stitching test suite."}]}]"#,
                    ),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"thinking","content":"Let's inspect src/store/write.rs and search for stitching tests before spawning a test subagent."},{"type":"tool_call","id":"call_read_1","name":"read_file","arguments":{"path":"src/store/write.rs"}}]}]"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_tool_read.clone(),
                parent_span_id: t1_root.clone(),
                name: "execute_tool read_file".into(),
                kind: 1,
                start_time_unix_nano: base_ns + 960 * ms,
                end_time_unix_nano: base_ns + 1_040 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "execute_tool"),
                    kv_str("gen_ai.tool.name", "read_file"),
                    kv_str("gen_ai.tool.call.id", "call_read_1"),
                    kv_str(
                        "gen_ai.tool.call.arguments",
                        r#"{"path":"src/store/write.rs","lines":"1..120"}"#,
                    ),
                    kv_str(
                        "gen_ai.tool.call.result",
                        r#"{"ok":true,"bytes":4820,"wal_mode":true}"#,
                    ),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_mcp_search.clone(),
                parent_span_id: t1_root.clone(),
                name: "tools/call github.search_code".into(),
                kind: 3,
                start_time_unix_nano: base_ns + 1_050 * ms,
                end_time_unix_nano: base_ns + 1_320 * ms,
                attributes: vec![
                    kv_str("mcp.method.name", "tools/call"),
                    kv_str("mcp.tool.name", "github.search_code"),
                    kv_str("gen_ai.tool.call.id", "call_mcp_1"),
                    kv_str(
                        "gen_ai.tool.call.arguments",
                        r#"{"query":"stitched_into_trace_id"}"#,
                    ),
                    kv_str(
                        "gen_ai.tool.call.result",
                        r#"{"matches":4,"files":["src/stitch.rs","src/store/write.rs"]}"#,
                    ),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_tool_agent.clone(),
                parent_span_id: t1_root.clone(),
                name: "execute_tool Agent".into(),
                kind: 1,
                start_time_unix_nano: base_ns + 1_350 * ms,
                end_time_unix_nano: base_ns + 4_100 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "execute_tool"),
                    kv_str("gen_ai.tool.name", "Agent"),
                    kv_str("gen_ai.tool.call.id", "call_subagent_1"),
                    kv_str(
                        "gen_ai.tool.call.arguments",
                        r#"{"prompt":"Run cargo test --test stitching and verify WAL cascade"}"#,
                    ),
                    kv_str("gen_ai.tool.call.result", r#"{"passed":8,"failed":0}"#),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t1_id.clone(),
                span_id: t1_llm2.clone(),
                parent_span_id: t1_root.clone(),
                name: "chat claude-sonnet-4-5".into(),
                kind: 3,
                start_time_unix_nano: base_ns + 4_150 * ms,
                end_time_unix_nano: base_ns + 5_150 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "anthropic"),
                    kv_str("gen_ai.request.model", "claude-sonnet-4-5"),
                    kv_str("gen_ai.response.model", "claude-sonnet-4-5"),
                    kv_int("gen_ai.usage.input_tokens", 17_220),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 16_400),
                    kv_int("gen_ai.usage.cache_creation.input_tokens", 0),
                    kv_int("gen_ai.usage.output_tokens", 610),
                    kv_str("session.id", session_id),
                    kv_str_arr("gen_ai.response.finish_reasons", &["end_turn"]),
                    kv_str(
                        "gen_ai.input.messages",
                        r#"[{"role":"tool","tool_call_id":"call_subagent_1","content":"All 8 stitching tests passed."}]"#,
                    ),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"text","content":"WAL hysteresis pruning and orphan stitching verified. All 8 integration tests pass with zero SQLITE_BUSY contention."}]}]"#,
                    ),
                ],
                events: vec![Event {
                    time_unix_nano: base_ns + 4_900 * ms,
                    name: "gen_ai.choice".into(),
                    attributes: vec![kv_str("finish_reason", "end_turn")],
                    ..Default::default()
                }],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
        ],
    );

    // --- Batch 2: Orphaned `claude -p` subagent trace (brand-new trace_id, empty parent_span_id!) ---
    let orphan_tid = hex_bytes("f9e8d7c6b5a403020100ffeeddccbbaa");
    let orphan_root = hex_bytes("2000000000000001");
    let orphan_llm = hex_bytes("2000000000000002");
    let orphan_bash = hex_bytes("2000000000000003");

    let batch2_orphan = make_request(
        "claude-code",
        "claude-code-subagent",
        "1.4.0",
        vec![
            kv_str("session.id", session_id),
            kv_int("process.pid", 42188),
            kv_int("process.parent_pid", 42100),
        ],
        vec![
            Span {
                trace_id: orphan_tid.clone(),
                span_id: orphan_root.clone(),
                parent_span_id: vec![], // Orphaned! No W3C traceparent!
                name: "invoke_agent subagent:test-runner".into(),
                kind: 1,
                start_time_unix_nano: base_ns + 1_420 * ms,
                end_time_unix_nano: base_ns + 3_950 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "invoke_agent"),
                    kv_str("gen_ai.agent.name", "subagent:test-runner"),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: orphan_tid.clone(),
                span_id: orphan_llm.clone(),
                parent_span_id: orphan_root.clone(),
                name: "chat claude-sonnet-4-5".into(),
                kind: 3,
                start_time_unix_nano: base_ns + 1_460 * ms,
                end_time_unix_nano: base_ns + 2_300 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "anthropic"),
                    kv_str("gen_ai.request.model", "claude-sonnet-4-5"),
                    kv_str("gen_ai.response.model", "claude-sonnet-4-5"),
                    kv_int("gen_ai.usage.input_tokens", 13_440),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 12_800),
                    kv_int("gen_ai.usage.output_tokens", 320),
                    kv_str("session.id", session_id),
                    kv_str(
                        "gen_ai.input.messages",
                        r#"[{"role":"user","parts":[{"type":"text","content":"Run cargo test --test stitching"}]}]"#,
                    ),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"tool_call","id":"call_bash_1","name":"bash","arguments":{"command":"cargo test --test stitching"}}]}]"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: orphan_tid.clone(),
                span_id: orphan_bash.clone(),
                parent_span_id: orphan_root.clone(),
                name: "execute_tool bash".into(),
                kind: 1,
                start_time_unix_nano: base_ns + 2_320 * ms,
                end_time_unix_nano: base_ns + 3_900 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "execute_tool"),
                    kv_str("gen_ai.tool.name", "bash"),
                    kv_str("gen_ai.tool.call.id", "call_bash_1"),
                    kv_str(
                        "gen_ai.tool.call.arguments",
                        r#"{"command":"cargo test --test stitching"}"#,
                    ),
                    kv_str(
                        "gen_ai.tool.call.result",
                        r#"{"exit_code":0,"stdout":"test result: ok. 8 passed; 0 failed"}"#,
                    ),
                    kv_str("session.id", session_id),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
        ],
    );

    // --- Batch 3: OpenAI PR Reviewer trace ---
    let t2_start = base_ns + 8_000 * ms;
    let t2_id = hex_bytes("b2c3d4e5f60708090a0b0c0d0e0f1020");
    let t2_root = hex_bytes("3000000000000001");
    let t2_llm1 = hex_bytes("3000000000000002");
    let t2_tool = hex_bytes("3000000000000003");
    let t2_llm2 = hex_bytes("3000000000000004");

    let batch3_openai = make_request(
        "pr-reviewer",
        "openai-agents-sdk",
        "0.9.2",
        vec![],
        vec![
            Span {
                trace_id: t2_id.clone(),
                span_id: t2_root.clone(),
                parent_span_id: vec![],
                name: "invoke_agent pr-review-workflow".into(),
                kind: 1,
                start_time_unix_nano: t2_start,
                end_time_unix_nano: t2_start + 2_450 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "invoke_agent"),
                    kv_str("gen_ai.agent.name", "pr-review-workflow"),
                    kv_str("gen_ai.conversation.id", "conv-pr-142"),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t2_id.clone(),
                span_id: t2_llm1.clone(),
                parent_span_id: t2_root.clone(),
                name: "chat gpt-4o".into(),
                kind: 3,
                start_time_unix_nano: t2_start + 40 * ms,
                end_time_unix_nano: t2_start + 1_100 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "openai"),
                    kv_str("gen_ai.request.model", "gpt-4o"),
                    kv_str("gen_ai.response.model", "gpt-4o"),
                    kv_int("gen_ai.usage.input_tokens", 12_000),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 8_400),
                    kv_int("gen_ai.usage.output_tokens", 540),
                    kv_str("gen_ai.conversation.id", "conv-pr-142"),
                    kv_str(
                        "gen_ai.input.messages",
                        r#"[{"role":"user","parts":[{"type":"text","content":"Review PR #142 for race conditions in the OTLP ingest queue."}]}]"#,
                    ),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"tool_call","id":"call_diff","name":"git_diff","arguments":{"pr":142}}]}]"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t2_id.clone(),
                span_id: t2_tool.clone(),
                parent_span_id: t2_root.clone(),
                name: "execute_tool git_diff".into(),
                kind: 1,
                start_time_unix_nano: t2_start + 1_120 * ms,
                end_time_unix_nano: t2_start + 1_310 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "execute_tool"),
                    kv_str("gen_ai.tool.name", "git_diff"),
                    kv_str("gen_ai.tool.call.id", "call_diff"),
                    kv_str("gen_ai.tool.call.arguments", r#"{"pr":142}"#),
                    kv_str(
                        "gen_ai.tool.call.result",
                        r#"{"files_changed":3,"insertions":148,"deletions":22}"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t2_id.clone(),
                span_id: t2_llm2.clone(),
                parent_span_id: t2_root.clone(),
                name: "chat gpt-4o-mini".into(),
                kind: 3,
                start_time_unix_nano: t2_start + 1_330 * ms,
                end_time_unix_nano: t2_start + 2_400 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "openai"),
                    kv_str("gen_ai.request.model", "gpt-4o-mini"),
                    kv_str("gen_ai.response.model", "gpt-4o-mini"),
                    kv_int("gen_ai.usage.input_tokens", 9_200),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 6_500),
                    kv_int("gen_ai.usage.output_tokens", 380),
                    kv_str("gen_ai.conversation.id", "conv-pr-142"),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"text","content":"LGTM: group-commit writer actor properly resolves oneshot acks after COMMIT."}]}]"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
        ],
    );

    // --- Batch 4: RAG pipeline with embedding + MCP error ---
    let t3_start = base_ns + 14_000 * ms;
    let t3_id = hex_bytes("c3d4e5f60708090a0b0c0d0e0f102030");
    let t3_root = hex_bytes("4000000000000001");
    let t3_emb = hex_bytes("4000000000000002");
    let t3_mcp_err = hex_bytes("4000000000000003");
    let t3_llm = hex_bytes("4000000000000004");

    let batch4_rag = make_request(
        "support-rag",
        "opentelemetry-genai",
        "0.33.0",
        vec![],
        vec![
            Span {
                trace_id: t3_id.clone(),
                span_id: t3_root.clone(),
                parent_span_id: vec![],
                name: "invoke_agent support-rag".into(),
                kind: 1,
                start_time_unix_nano: t3_start,
                end_time_unix_nano: t3_start + 1_850 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "invoke_agent"),
                    kv_str("gen_ai.agent.name", "support-rag"),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t3_id.clone(),
                span_id: t3_emb.clone(),
                parent_span_id: t3_root.clone(),
                name: "embeddings text-embedding-3-small".into(),
                kind: 3,
                start_time_unix_nano: t3_start + 30 * ms,
                end_time_unix_nano: t3_start + 210 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "embeddings"),
                    kv_str("gen_ai.provider.name", "openai"),
                    kv_str("gen_ai.request.model", "text-embedding-3-small"),
                    kv_int("gen_ai.usage.input_tokens", 1_200),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t3_id.clone(),
                span_id: t3_mcp_err.clone(),
                parent_span_id: t3_root.clone(),
                name: "resources/read kb://runbooks/wal".into(),
                kind: 3,
                start_time_unix_nano: t3_start + 220 * ms,
                end_time_unix_nano: t3_start + 980 * ms,
                attributes: vec![
                    kv_str("mcp.method.name", "resources/read"),
                    kv_str("mcp.tool.name", "kb.read_resource"),
                    kv_str(
                        "gen_ai.tool.call.arguments",
                        r#"{"uri":"kb://runbooks/wal"}"#,
                    ),
                    kv_str(
                        "gen_ai.tool.call.result",
                        r#"{"error":"upstream timeout after 750ms"}"#,
                    ),
                ],
                status: Some(Status {
                    code: 2,
                    message: "MCP resource timeout: kb://runbooks/wal".into(),
                }),
                ..Default::default()
            },
            Span {
                trace_id: t3_id.clone(),
                span_id: t3_llm.clone(),
                parent_span_id: t3_root.clone(),
                name: "chat gpt-4o-mini".into(),
                kind: 3,
                start_time_unix_nano: t3_start + 1_000 * ms,
                end_time_unix_nano: t3_start + 1_820 * ms,
                attributes: vec![
                    kv_str("gen_ai.operation.name", "chat"),
                    kv_str("gen_ai.provider.name", "openai"),
                    kv_str("gen_ai.request.model", "gpt-4o-mini"),
                    kv_int("gen_ai.usage.input_tokens", 4_800),
                    kv_int("gen_ai.usage.cache_read.input_tokens", 2_400),
                    kv_int("gen_ai.usage.output_tokens", 290),
                    kv_str(
                        "gen_ai.output.messages",
                        r#"[{"role":"assistant","parts":[{"type":"text","content":"The knowledge-base MCP timed out; using cached runbook summary instead."}]}]"#,
                    ),
                ],
                status: Some(Status {
                    code: 1,
                    message: String::new(),
                }),
                ..Default::default()
            },
        ],
    );

    vec![batch1_main, batch2_orphan, batch3_openai, batch4_rag]
}

/// Generates normalized, priced spans ready to ingest directly into a `Store`.
pub fn generate_demo_spans(pricing: &PricingEngine) -> Vec<NormalizedSpan> {
    let now_ns = current_time_ns();
    let mut all = Vec::new();
    for req in generate_demo_requests() {
        let res = normalize_export_request(&req, pricing, now_ns);
        all.extend(res.spans);
    }
    all
}

/// POSTs generated demo OTLP requests as real `application/x-protobuf` to `<base_url>/v1/traces`.
pub async fn send_demo_otlp(base_url: &str) -> Result<usize> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let stripped = trimmed.strip_prefix("http://").ok_or_else(|| {
        AppError::Usage(format!(
            "--send-otlp expects an http:// URL, got '{base_url}'"
        ))
    })?;
    let (host_port, base_path) = match stripped.split_once('/') {
        Some((hp, path)) => (hp, format!("/{}", path.trim_end_matches('/'))),
        None => (stripped, String::new()),
    };
    let target_path = if base_path.ends_with("/v1/traces") {
        base_path
    } else {
        format!("{base_path}/v1/traces")
    };

    let requests = generate_demo_requests();
    let mut total_spans = 0usize;

    for req in requests {
        let span_count: usize = req
            .resource_spans
            .iter()
            .flat_map(|rs| &rs.scope_spans)
            .map(|ss| ss.spans.len())
            .sum();
        let body = req.encode_to_vec();

        let mut stream = TcpStream::connect(host_port).await.map_err(|e| {
            AppError::Ingest(format!(
                "failed to connect to OTLP endpoint {host_port}: {e}"
            ))
        })?;
        let header = format!(
            "POST {target_path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).await?;
        stream.write_all(&body).await?;
        stream.flush().await?;

        let mut resp_buf = Vec::new();
        stream.read_to_end(&mut resp_buf).await?;
        let status_line = String::from_utf8_lossy(&resp_buf)
            .lines()
            .next()
            .unwrap_or("")
            .to_string();
        if !status_line.contains(" 200 ") {
            return Err(AppError::Ingest(format!(
                "OTLP endpoint returned non-200 status: {status_line}"
            )));
        }
        total_spans += span_count;
    }

    Ok(total_spans)
}

fn make_request(
    service_name: &str,
    scope_name: &str,
    scope_version: &str,
    mut extra_resource_attrs: Vec<KeyValue>,
    spans: Vec<Span>,
) -> ExportTraceServiceRequest {
    let mut res_attrs = vec![kv_str("service.name", service_name)];
    res_attrs.append(&mut extra_resource_attrs);
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource {
                attributes: res_attrs,
                ..Default::default()
            }),
            scope_spans: vec![ScopeSpans {
                scope: Some(InstrumentationScope {
                    name: scope_name.to_string(),
                    version: scope_version.to_string(),
                    ..Default::default()
                }),
                spans,
                ..Default::default()
            }],
            ..Default::default()
        }],
    }
}

fn hex_bytes(s: &str) -> Vec<u8> {
    hex::decode(s).expect("valid static hex literal")
}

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

fn kv_str_arr(k: &str, vals: &[&str]) -> KeyValue {
    KeyValue {
        key: k.to_string(),
        value: Some(AnyValue {
            value: Some(Value::ArrayValue(ArrayValue {
                values: vals
                    .iter()
                    .map(|s| AnyValue {
                        value: Some(Value::StringValue((*s).to_string())),
                    })
                    .collect(),
            })),
        }),
        ..Default::default()
    }
}
