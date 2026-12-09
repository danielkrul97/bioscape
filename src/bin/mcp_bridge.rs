//! `bioscape-mcp`: the stdio MCP server Claude Code launches (see
//! `.mcp.json`). It is a relay: `tools/list` and `tools/call` go to the
//! renderer's localhost endpoint (`renderer::mcp`), everything else is
//! answered here, so the handshake works before the window exists. Each
//! tool call runs on its own thread with its own pooled connection, so a
//! long `wait_for_generation` never blocks a concurrent `get_status`. While
//! the renderer is down the static catalog is served and calls fail with a
//! hint; a watcher reconnects and sends `tools/list_changed` on every
//! up/down transition so the client refreshes its view.

use bioscape::mcp::{
    catalog_values, error_response, notification, parse_message, read_line_message, request,
    response, write_message, McpSession, ToolHost, ToolResult, HOST, INSTRUCTIONS, INVALID_PARAMS,
    SERVER_NAME, SERVER_VERSION,
};
use serde_json::{json, Value};
use std::io::{self, BufReader, BufWriter};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Longer than the renderer's own reply timeout, so the renderer's error
/// message wins over a silent socket timeout.
const READ_TIMEOUT: Duration = Duration::from_secs(700);
const CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const PROBE_INTERVAL: Duration = Duration::from_secs(2);
/// Idle connections kept for reuse; more are opened on demand.
const POOL_MAX_IDLE: usize = 4;

struct Conn {
    reader: BufReader<TcpStream>,
    writer: BufWriter<TcpStream>,
}

impl Conn {
    /// Connect and run the MCP handshake as a client of the renderer.
    fn open(addr: SocketAddr, id: u64) -> Result<Self, String> {
        let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
            .map_err(|e| format!("connect {addr}: {e}"))?;
        stream
            .set_read_timeout(Some(READ_TIMEOUT))
            .map_err(|e| e.to_string())?;
        let _ = stream.set_nodelay(true);
        let reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
        let mut conn = Self {
            reader,
            writer: BufWriter::new(stream),
        };
        let init = conn.call(
            id,
            "initialize",
            json!({
                "protocolVersion": bioscape::mcp::DEFAULT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "bioscape-mcp bridge", "version": SERVER_VERSION},
            }),
        )?;
        let name = init
            .get("serverInfo")
            .and_then(|s| s.get("name"))
            .and_then(Value::as_str);
        if name != Some(SERVER_NAME) {
            return Err(format!("{addr} is not a Bioscape renderer"));
        }
        write_message(&mut conn.writer, &notification("notifications/initialized"))
            .map_err(|e| format!("write to renderer failed: {e}"))?;
        Ok(conn)
    }

    /// One request/response round trip. Any transport error poisons the
    /// connection; the caller drops it.
    fn call(&mut self, id: u64, method: &str, params: Value) -> Result<Value, String> {
        write_message(&mut self.writer, &request(json!(id), method, params))
            .map_err(|e| format!("write to renderer failed: {e}"))?;
        loop {
            let line = match read_line_message(&mut self.reader) {
                Ok(Some(line)) => line,
                Ok(None) => return Err("renderer closed the connection".into()),
                Err(e) => return Err(format!("read from renderer failed: {e}")),
            };
            let Ok(message) = parse_message(&line) else {
                continue;
            };
            if message.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = message.get("error") {
                return Err(format!("renderer error: {error}"));
            }
            return Ok(message.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

/// Connections to the renderer shared by every worker thread, plus the
/// up/down state the watcher and the workers both update.
struct Link {
    addr: SocketAddr,
    idle: Mutex<Vec<Conn>>,
    online: AtomicBool,
    /// The client finished its handshake; transitions are announced only
    /// from then on (the spec forbids unsolicited traffic before that, and the
    /// first `tools/list` reflects the current state anyway).
    ready: AtomicBool,
    next_id: AtomicU64,
    stdout: Mutex<io::Stdout>,
}

impl Link {
    fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            idle: Mutex::new(Vec::new()),
            online: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            stdout: Mutex::new(io::stdout()),
        }
    }

    fn id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn write(&self, message: &Value) -> bool {
        match self.stdout.lock() {
            Ok(mut out) => write_message(&mut *out, message).is_ok(),
            Err(_) => false,
        }
    }

    /// Record the renderer's reachability; a transition tells the client to
    /// refresh its tool list (the live catalog may differ from the static one).
    fn set_online(&self, online: bool) {
        if self.online.swap(online, Ordering::SeqCst) != online {
            eprintln!(
                "bioscape-mcp: renderer {} ({})",
                if online { "is up" } else { "went away" },
                self.addr
            );
            if self.ready.load(Ordering::SeqCst) {
                self.write(&notification("notifications/tools/list_changed"));
            }
        }
    }

    /// Startup probe: records reachability without announcing it.
    fn initial_probe(&self) {
        match Conn::open(self.addr, self.id()) {
            Ok(conn) => {
                self.online.store(true, Ordering::SeqCst);
                self.give_back(conn);
                eprintln!("bioscape-mcp: connected to renderer at {}", self.addr);
            }
            Err(e) => {
                self.online.store(false, Ordering::SeqCst);
                eprintln!("bioscape-mcp: renderer not up yet ({e}); will keep probing");
            }
        }
    }

    fn take_conn(&self) -> Result<Conn, String> {
        if let Some(conn) = self.idle.lock().ok().and_then(|mut idle| idle.pop()) {
            return Ok(conn);
        }
        match Conn::open(self.addr, self.id()) {
            Ok(conn) => {
                self.set_online(true);
                Ok(conn)
            }
            Err(e) => {
                self.set_online(false);
                Err(e)
            }
        }
    }

    fn give_back(&self, conn: Conn) {
        if let Ok(mut idle) = self.idle.lock() {
            if idle.len() < POOL_MAX_IDLE {
                idle.push(conn);
            }
        }
    }

    /// Round trip on a pooled connection; a transport failure drops the
    /// connection and marks the renderer offline.
    fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let mut conn = self.take_conn()?;
        match conn.call(self.id(), method, params) {
            Ok(result) => {
                self.give_back(conn);
                Ok(result)
            }
            Err(e) => {
                drop(conn);
                if let Ok(mut idle) = self.idle.lock() {
                    idle.clear();
                }
                self.set_online(false);
                Err(e)
            }
        }
    }

    fn offline_hint(&self, err: &str) -> String {
        format!(
            "Bioscape renderer is not reachable at {} ({err}). Start it in the project directory \
             with `cargo run --features dev` (the MCP endpoint is on by default; \
             BIOSCAPE_MCP_PORT changes the port) and call the tool again.",
            self.addr
        )
    }

    fn call_tool(&self, name: &str, arguments: Value) -> ToolResult {
        match self.call("tools/call", json!({"name": name, "arguments": arguments})) {
            Ok(result) => ToolResult::from_value(&result)
                .unwrap_or_else(|| ToolResult::error(format!("malformed tool result: {result}"))),
            Err(e) => ToolResult::error(self.offline_hint(&e)),
        }
    }
}

/// Session-level methods (initialize, list, ping) run on the main thread
/// through the shared protocol handler; tool calls are relayed elsewhere.
struct Relay {
    link: Arc<Link>,
}

impl ToolHost for Relay {
    fn list_tools(&mut self) -> Vec<Value> {
        match self.link.call("tools/list", json!({})) {
            Ok(result) => result
                .get("tools")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_else(catalog_values),
            Err(e) => {
                eprintln!("bioscape-mcp: serving the static catalog ({e})");
                catalog_values()
            }
        }
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> ToolResult {
        self.link.call_tool(name, arguments)
    }

    fn instructions(&self) -> Option<String> {
        Some(format!(
            "{INSTRUCTIONS} This bridge relays to the renderer window; if it is not running, \
             tools return an error with start instructions and the tool list refreshes \
             automatically once it is up."
        ))
    }
}

/// While offline, probe the renderer; the first successful connection is
/// kept for the pool and announces the transition.
fn spawn_watcher(link: Arc<Link>) {
    thread::Builder::new()
        .name("bioscape-mcp-watch".into())
        .spawn(move || loop {
            thread::sleep(PROBE_INTERVAL);
            if link.online.load(Ordering::SeqCst) {
                continue;
            }
            if let Ok(conn) = link.take_conn() {
                link.give_back(conn);
            }
        })
        .expect("spawn watcher thread");
}

/// A `tools/call` request answered from its own thread so concurrent calls
/// (a long wait next to a quick status read) proceed independently. The
/// handle lets `main` finish in-flight calls before it exits on EOF.
fn spawn_tool_call(link: Arc<Link>, id: Value, params: Value) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name("bioscape-mcp-call".into())
        .spawn(move || {
            let reply = match params.get("name").and_then(Value::as_str) {
                None => error_response(id, INVALID_PARAMS, "tools/call needs `name`"),
                Some(name) => {
                    let arguments = match params.get("arguments") {
                        None | Some(Value::Null) => json!({}),
                        Some(Value::Object(m)) => Value::Object(m.clone()),
                        Some(_) => {
                            let _ = link.write(&error_response(
                                id,
                                INVALID_PARAMS,
                                "`arguments` must be an object",
                            ));
                            return;
                        }
                    };
                    response(id, link.call_tool(name, arguments).to_value())
                }
            };
            let _ = link.write(&reply);
        })
        .expect("spawn tool call thread")
}

fn parse_args() -> SocketAddr {
    let mut host = HOST.to_string();
    let mut port = bioscape::mcp::port_from_env();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => port = args.next().and_then(|p| p.parse().ok()).unwrap_or(port),
            "--host" => host = args.next().unwrap_or(host),
            "-h" | "--help" => {
                eprintln!(
                    "usage: bioscape-mcp [--host H] [--port N]   (env {}=N)",
                    bioscape::mcp::PORT_ENV
                );
                std::process::exit(0);
            }
            other => {
                if let Some(p) = other.strip_prefix("--port=") {
                    port = p.parse().unwrap_or(port);
                } else if let Some(h) = other.strip_prefix("--host=") {
                    host = h.to_string();
                } else {
                    eprintln!("bioscape-mcp: ignoring unknown argument {other:?}");
                }
            }
        }
    }
    format!("{host}:{port}").parse().unwrap_or_else(|e| {
        eprintln!("bioscape-mcp: bad address {host}:{port} ({e})");
        std::process::exit(2);
    })
}

fn main() {
    let addr = parse_args();
    let link = Arc::new(Link::new(addr));
    link.initial_probe();
    spawn_watcher(Arc::clone(&link));
    let mut relay = Relay {
        link: Arc::clone(&link),
    };
    let mut session = McpSession::default();
    let mut in_flight: Vec<thread::JoinHandle<()>> = Vec::new();
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        in_flight.retain(|h| !h.is_finished());
        let line = match read_line_message(&mut reader) {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) => {
                eprintln!("bioscape-mcp: stdin error: {e}");
                break;
            }
        };
        let message = match parse_message(&line) {
            Ok(message) => message,
            Err(error) => {
                if !link.write(&error) {
                    break;
                }
                continue;
            }
        };
        let is_call = message.get("method").and_then(Value::as_str) == Some("tools/call");
        let id = message.get("id").cloned().filter(|v| !v.is_null());
        if let (true, Some(id)) = (is_call, id) {
            let params = message.get("params").cloned().unwrap_or(Value::Null);
            in_flight.push(spawn_tool_call(Arc::clone(&link), id, params));
            continue;
        }
        if let Some(reply) = session.handle(&message, &mut relay) {
            if !link.write(&reply) {
                break;
            }
        }
        if session.initialized {
            link.ready.store(true, Ordering::SeqCst);
        }
    }
    // Replies to calls still running belong to the client that just closed
    // its side; let them land before the process goes away.
    for handle in in_flight {
        let _ = handle.join();
    }
    eprintln!("bioscape-mcp: stdin closed, exiting");
}
