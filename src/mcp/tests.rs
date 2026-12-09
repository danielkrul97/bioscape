use super::*;
use serde_json::{json, Value};
use std::collections::HashSet;

struct EchoHost {
    calls: Vec<(String, Value)>,
}

impl ToolHost for EchoHost {
    fn list_tools(&mut self) -> Vec<Value> {
        catalog_values()
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> ToolResult {
        self.calls.push((name.to_string(), arguments.clone()));
        if name == "boom" {
            ToolResult::error("boom failed")
        } else {
            ToolResult::json(&json!({"echo": name, "args": arguments}))
        }
    }

    fn instructions(&self) -> Option<String> {
        Some("hi".into())
    }
}

fn host() -> EchoHost {
    EchoHost { calls: Vec::new() }
}

#[test]
fn initialize_echoes_client_protocol_version_and_advertises_tools() {
    let mut session = McpSession::default();
    let mut host = host();
    let msg = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "clientInfo": {"name": "claude-code"}}});
    let reply = session
        .handle(&msg, &mut host)
        .expect("initialize is a request");
    assert_eq!(reply["id"], 1);
    assert_eq!(reply["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(
        reply["result"]["capabilities"]["tools"]["listChanged"],
        true
    );
    assert_eq!(reply["result"]["serverInfo"]["name"], SERVER_NAME);
    assert_eq!(reply["result"]["instructions"], "hi");
    assert_eq!(session.client_name.as_deref(), Some("claude-code"));
    assert!(!session.initialized);
    assert!(session
        .handle(
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            &mut host
        )
        .is_none());
    assert!(session.initialized);
}

#[test]
fn initialize_without_version_uses_default() {
    let mut session = McpSession::default();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": "a", "method": "initialize"}),
            &mut host(),
        )
        .unwrap();
    assert_eq!(reply["result"]["protocolVersion"], DEFAULT_PROTOCOL_VERSION);
    assert_eq!(reply["id"], "a");
}

#[test]
fn tools_list_returns_catalog_with_schemas() {
    let mut session = McpSession::default();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            &mut host(),
        )
        .unwrap();
    let tools = reply["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), catalog().len());
    for t in tools {
        assert!(t["name"].is_string());
        assert!(!t["description"].as_str().unwrap().is_empty());
        assert_eq!(t["inputSchema"]["type"], "object");
        assert!(t["inputSchema"]["properties"].is_object());
    }
}

#[test]
fn tools_call_routes_to_host_and_wraps_result() {
    let mut session = McpSession::default();
    let mut host = host();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "get_status", "arguments": {"x": 1}}}),
            &mut host,
        )
        .unwrap();
    assert_eq!(host.calls.len(), 1);
    assert_eq!(host.calls[0].0, "get_status");
    assert_eq!(host.calls[0].1, json!({"x": 1}));
    assert_eq!(reply["result"]["isError"], false);
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert_eq!(parsed["echo"], "get_status");
}

#[test]
fn tools_call_without_arguments_passes_empty_object() {
    let mut session = McpSession::default();
    let mut host = host();
    session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "pause"}}),
            &mut host,
        )
        .unwrap();
    assert_eq!(host.calls[0].1, json!({}));
}

#[test]
fn tools_call_errors_surface_as_is_error_not_jsonrpc_error() {
    let mut session = McpSession::default();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "boom"}}),
            &mut host(),
        )
        .unwrap();
    assert!(reply.get("error").is_none());
    assert_eq!(reply["result"]["isError"], true);
    assert_eq!(reply["result"]["content"][0]["text"], "boom failed");
}

#[test]
fn invalid_params_and_unknown_methods_are_jsonrpc_errors() {
    let mut session = McpSession::default();
    let mut host = host();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {}}),
            &mut host,
        )
        .unwrap();
    assert_eq!(reply["error"]["code"], INVALID_PARAMS);
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                    "params": {"name": "x", "arguments": [1]}}),
            &mut host,
        )
        .unwrap();
    assert_eq!(reply["error"]["code"], INVALID_PARAMS);
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 8, "method": "nope"}),
            &mut host,
        )
        .unwrap();
    assert_eq!(reply["error"]["code"], METHOD_NOT_FOUND);
    assert!(host.calls.is_empty());
}

#[test]
fn notifications_and_client_responses_yield_nothing() {
    let mut session = McpSession::default();
    let mut host = host();
    assert!(session
        .handle(
            &json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}),
            &mut host
        )
        .is_none());
    assert!(session
        .handle(
            &json!({"jsonrpc": "2.0", "method": "whatever/unknown"}),
            &mut host
        )
        .is_none());
    assert!(session
        .handle(&json!({"jsonrpc": "2.0", "id": 9, "result": {}}), &mut host)
        .is_none());
    let reply = session.handle(&json!([1, 2]), &mut host).unwrap();
    assert_eq!(reply["error"]["code"], INVALID_REQUEST);
}

#[test]
fn ping_and_empty_capability_lists_answer() {
    let mut session = McpSession::default();
    let mut host = host();
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 10, "method": "ping"}),
            &mut host,
        )
        .unwrap();
    assert_eq!(reply["result"], json!({}));
    let reply = session
        .handle(
            &json!({"jsonrpc": "2.0", "id": 11, "method": "resources/list"}),
            &mut host,
        )
        .unwrap();
    assert_eq!(reply["result"]["resources"], json!([]));
}

#[test]
fn framing_round_trips_and_skips_blank_lines() {
    let mut buf = Vec::new();
    write_message(&mut buf, &json!({"a": 1})).unwrap();
    write_message(&mut buf, &json!({"b": "x\ny"})).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert_eq!(text.lines().count(), 2, "one message per line: {text:?}");
    let mut reader = std::io::Cursor::new(format!("\n\n{text}\n"));
    let first = read_line_message(&mut reader).unwrap().unwrap();
    assert_eq!(parse_message(&first).unwrap(), json!({"a": 1}));
    let second = read_line_message(&mut reader).unwrap().unwrap();
    assert_eq!(parse_message(&second).unwrap()["b"], "x\ny");
    assert!(read_line_message(&mut reader).unwrap().is_none());
    let err = parse_message("{not json").unwrap_err();
    assert_eq!(err["error"]["code"], PARSE_ERROR);
}

#[test]
fn tool_result_round_trips_through_json() {
    let result = ToolResult::json(&json!({"k": [1, 2]})).with_image_png(&[1, 2, 3, 4]);
    let value = result.to_value();
    assert_eq!(value["content"][1]["mimeType"], "image/png");
    assert_eq!(value["content"][1]["data"], "AQIDBA==");
    assert_eq!(ToolResult::from_value(&value).unwrap(), result);
    assert_eq!(result.text_joined(), r#"{"k":[1,2]}"#);
}

#[test]
fn base64_matches_known_vectors() {
    assert_eq!(base64_encode(b""), "");
    assert_eq!(base64_encode(b"f"), "Zg==");
    assert_eq!(base64_encode(b"fo"), "Zm8=");
    assert_eq!(base64_encode(b"foo"), "Zm9v");
    assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
}

#[test]
fn catalog_names_are_unique_snake_case_and_filters_are_objects() {
    let tools = catalog();
    let mut seen = HashSet::new();
    for t in &tools {
        assert!(seen.insert(t.name), "duplicate tool {}", t.name);
        assert!(
            t.name.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
            "tool name {} is not snake_case",
            t.name
        );
        assert_eq!(t.input_schema["additionalProperties"], false);
        if let Some(filter) = t.input_schema["properties"].get("filter") {
            assert_eq!(filter["type"], "object");
            assert!(filter["properties"]["cell_ids"].is_object());
        }
        if let Some(required) = t.input_schema.get("required") {
            for r in required.as_array().unwrap() {
                let key = r.as_str().unwrap();
                assert!(
                    t.input_schema["properties"].get(key).is_some(),
                    "{}: required {key} missing",
                    t.name
                );
            }
        }
    }
    assert!(find_tool("get_status").is_some());
    assert!(find_tool("nope").is_none());
    assert!(tools.len() >= 35);
}

#[test]
fn port_env_fallback() {
    assert!(DEFAULT_PORT > 1024);
    assert_eq!(HOST, "127.0.0.1");
}
