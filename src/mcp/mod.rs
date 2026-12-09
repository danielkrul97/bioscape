//! Model Context Protocol surface shared by the renderer (which serves it
//! over a localhost TCP socket) and the `bioscape-mcp` stdio bridge that
//! Claude Code launches: JSON-RPC framing, the MCP handshake and the tool
//! catalog. No Bevy types — the bridge must stay a thin relay.

pub mod catalog;
pub mod protocol;

pub use catalog::*;
pub use protocol::*;

pub const SERVER_NAME: &str = "bioscape";
pub const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Version offered when the client names none; otherwise the client's own
/// version is echoed (the spec requires it when the server supports it, and
/// a tools-only server is compatible with every revision so far).
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";

pub const DEFAULT_PORT: u16 = 7433;
pub const PORT_ENV: &str = "BIOSCAPE_MCP_PORT";
pub const HOST: &str = "127.0.0.1";

pub fn port_from_env() -> u16 {
    std::env::var(PORT_ENV)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_PORT)
}

#[cfg(test)]
mod tests;
