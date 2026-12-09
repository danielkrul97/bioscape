//! Transport-agnostic MCP session: feed it one parsed JSON-RPC message at a
//! time and write back whatever it returns. Framing is newline-delimited
//! JSON (the MCP stdio transport); the renderer reuses the same framing on
//! its TCP socket so the bridge can relay messages verbatim.

use serde_json::{json, Map, Value};
use std::io::{self, BufRead, Write};

use super::{DEFAULT_PROTOCOL_VERSION, SERVER_NAME, SERVER_VERSION};

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

/// Result of one tool call as MCP content blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    pub content: Vec<Value>,
    pub is_error: bool,
}

impl ToolResult {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            content: vec![json!({"type": "text", "text": text.into()})],
            is_error: false,
        }
    }

    /// Compact JSON keeps large listings readable by the model without the
    /// indentation overhead of pretty printing.
    pub fn json(value: &Value) -> Self {
        Self::text(value.to_string())
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            content: vec![json!({"type": "text", "text": message.into()})],
            is_error: true,
        }
    }

    pub fn with_image_png(mut self, png: &[u8]) -> Self {
        self.content.push(json!({
            "type": "image",
            "data": base64_encode(png),
            "mimeType": "image/png",
        }));
        self
    }

    pub fn to_value(&self) -> Value {
        json!({"content": self.content, "isError": self.is_error})
    }

    pub fn from_value(v: &Value) -> Option<Self> {
        let content = v.get("content")?.as_array()?.clone();
        let is_error = v.get("isError").and_then(Value::as_bool).unwrap_or(false);
        Some(Self { content, is_error })
    }

    /// Concatenated text blocks (diagnostics / tests).
    pub fn text_joined(&self) -> String {
        self.content
            .iter()
            .filter_map(|c| c.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Whatever executes tools behind a session: the renderer's main thread or
/// the bridge's relay to the renderer.
pub trait ToolHost {
    /// Tool objects as served by `tools/list` (see `ToolDef::to_value`).
    fn list_tools(&mut self) -> Vec<Value>;
    fn call_tool(&mut self, name: &str, arguments: Value) -> ToolResult;
    /// Free-form guidance returned from `initialize` for the model.
    fn instructions(&self) -> Option<String> {
        None
    }
}

#[derive(Debug, Default, Clone)]
pub struct McpSession {
    pub initialized: bool,
    pub protocol_version: Option<String>,
    pub client_name: Option<String>,
}

impl McpSession {
    /// Handle one incoming message. Requests (with `id`) yield a response;
    /// notifications and client responses yield `None`.
    pub fn handle(&mut self, msg: &Value, host: &mut dyn ToolHost) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(error_response(
                Value::Null,
                INVALID_REQUEST,
                "message is not a JSON object",
            ));
        };
        let id = obj.get("id").cloned().filter(|v| !v.is_null());
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            // A response to a server-initiated request carries `result` or
            // `error` and must not be answered; anything else is malformed.
            if obj.contains_key("result") || obj.contains_key("error") {
                return None;
            }
            return id.map(|id| error_response(id, INVALID_REQUEST, "missing method"));
        };
        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        match method {
            "initialize" => {
                let requested = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(DEFAULT_PROTOCOL_VERSION)
                    .to_string();
                self.protocol_version = Some(requested.clone());
                self.client_name = params
                    .get("clientInfo")
                    .and_then(|c| c.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let mut result = json!({
                    "protocolVersion": requested,
                    "capabilities": {"tools": {"listChanged": true}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                });
                if let Some(text) = host.instructions() {
                    result["instructions"] = Value::String(text);
                }
                id.map(|id| response(id, result))
            }
            "notifications/initialized" => {
                self.initialized = true;
                None
            }
            "ping" => id.map(|id| response(id, json!({}))),
            "tools/list" => {
                let tools = host.list_tools();
                id.map(|id| response(id, json!({"tools": tools})))
            }
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return id
                        .map(|id| error_response(id, INVALID_PARAMS, "tools/call needs `name`"));
                };
                let arguments = match params.get("arguments") {
                    None | Some(Value::Null) => Value::Object(Map::new()),
                    Some(Value::Object(m)) => Value::Object(m.clone()),
                    Some(_) => {
                        return id.map(|id| {
                            error_response(id, INVALID_PARAMS, "`arguments` must be an object")
                        })
                    }
                };
                let result = host.call_tool(name, arguments);
                id.map(|id| response(id, result.to_value()))
            }
            // Declared-absent capabilities, answered empty so a curious client
            // gets a well-formed reply instead of an error.
            "resources/list" => id.map(|id| response(id, json!({"resources": []}))),
            "resources/templates/list" => {
                id.map(|id| response(id, json!({"resourceTemplates": []})))
            }
            "prompts/list" => id.map(|id| response(id, json!({"prompts": []}))),
            other => {
                if other.starts_with("notifications/") {
                    return None;
                }
                id.map(|id| {
                    error_response(id, METHOD_NOT_FOUND, format!("unknown method `{other}`"))
                })
            }
        }
    }
}

pub fn response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

pub fn error_response(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

pub fn notification(method: &str) -> Value {
    json!({"jsonrpc": "2.0", "method": method})
}

pub fn request(id: Value, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// Parse one line. A syntax error becomes a parse-error response (id null)
/// so the transport loop can answer it uniformly.
pub fn parse_message(line: &str) -> Result<Value, Value> {
    serde_json::from_str(line)
        .map_err(|e| error_response(Value::Null, PARSE_ERROR, format!("parse error: {e}")))
}

/// Next non-blank line without its terminator; `None` at EOF.
pub fn read_line_message(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if !trimmed.trim().is_empty() {
            return Ok(Some(trimmed.to_string()));
        }
    }
}

/// One message per line; `serde_json` never emits raw newlines inside a
/// document, so the framing invariant holds.
pub fn write_message(writer: &mut impl Write, message: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, message)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}
