//! Listener thread: accepts localhost connections, runs one `McpSession`
//! per connection and hands every `tools/call` to the main thread.

use bevy::prelude::{debug, warn};
use bioscape::mcp::{
    catalog_values, parse_message, read_line_message, write_message, McpSession, ToolHost,
    ToolResult, HOST, INSTRUCTIONS,
};
use std::io::{BufReader, BufWriter};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::Duration;

use super::Incoming;

/// Longer than the longest deferred tool (`wait_for_generation`, 600 s) so
/// a live wait never trips it; only a window that stopped updating does.
const REPLY_TIMEOUT: Duration = Duration::from_secs(660);

pub(super) fn spawn_listener(port: u16) -> std::io::Result<(Receiver<Incoming>, u16)> {
    let listener = TcpListener::bind((HOST, port))?;
    let port = listener.local_addr()?.port();
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("mcp-accept".into())
        .spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => {
                        let tx = tx.clone();
                        if let Err(e) = thread::Builder::new()
                            .name("mcp-conn".into())
                            .spawn(move || serve(stream, tx))
                        {
                            warn!("mcp: cannot spawn connection thread: {e}");
                        }
                    }
                    Err(e) => warn!("mcp: accept failed: {e}"),
                }
            }
        })?;
    Ok((rx, port))
}

struct MainThreadHost {
    tx: Sender<Incoming>,
}

impl ToolHost for MainThreadHost {
    fn list_tools(&mut self) -> Vec<serde_json::Value> {
        catalog_values()
    }

    fn call_tool(&mut self, name: &str, arguments: serde_json::Value) -> ToolResult {
        let (reply, rx) = mpsc::channel();
        let incoming = Incoming {
            name: name.to_string(),
            arguments,
            reply,
        };
        if self.tx.send(incoming).is_err() {
            return ToolResult::error("simulation is shutting down");
        }
        match rx.recv_timeout(REPLY_TIMEOUT) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => ToolResult::error(format!(
                "tool `{name}` got no reply within {}s (is the window frozen?)",
                REPLY_TIMEOUT.as_secs()
            )),
            Err(RecvTimeoutError::Disconnected) => {
                ToolResult::error("tool call dropped (simulation shutting down)")
            }
        }
    }

    fn instructions(&self) -> Option<String> {
        Some(INSTRUCTIONS.to_string())
    }
}

fn serve(stream: TcpStream, tx: Sender<Incoming>) {
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "?".into());
    let _ = stream.set_nodelay(true);
    let Ok(read_half) = stream.try_clone() else {
        warn!("mcp: cannot clone socket for {peer}");
        return;
    };
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(stream);
    let mut session = McpSession::default();
    let mut host = MainThreadHost { tx };
    debug!("mcp: client connected ({peer})");
    loop {
        let line = match read_line_message(&mut reader) {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) => {
                debug!("mcp: read error from {peer}: {e}");
                break;
            }
        };
        let response = match parse_message(&line) {
            Ok(message) => session.handle(&message, &mut host),
            Err(error) => Some(error),
        };
        if let Some(response) = response {
            if let Err(e) = write_message(&mut writer, &response) {
                debug!("mcp: write error to {peer}: {e}");
                break;
            }
        }
    }
    debug!("mcp: client disconnected ({peer})");
}
