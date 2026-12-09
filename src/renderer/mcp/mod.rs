//! MCP control plane: a localhost TCP endpoint speaking the MCP stdio
//! framing (newline-delimited JSON-RPC), served by a listener thread. Tool
//! calls cross to the main thread through a channel and run inside
//! `mcp_dispatch` with full ECS access, so an agent in Claude Code can read
//! and steer the very simulation the user is watching. Claude Code reaches
//! the socket through the `bioscape-mcp` stdio bridge (`src/bin/mcp_bridge.rs`).

mod args;
mod control;
mod edit;
mod filters;
mod genes;
mod observe;
mod params;
mod server;
mod tools;
mod view;

#[cfg(test)]
mod tests;

use bevy::prelude::*;
use bioscape::mcp::ToolResult;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Mutex;
use std::time::Instant;

pub(super) struct McpPlugin {
    pub(super) port: Option<u16>,
}

/// One tool call waiting for the main thread; `reply` wakes the
/// connection thread that is blocked on it.
pub(super) struct Incoming {
    pub(super) name: String,
    pub(super) arguments: serde_json::Value,
    pub(super) reply: Sender<ToolResult>,
}

#[derive(Resource)]
pub(super) struct McpServer {
    inbox: Option<Mutex<Receiver<Incoming>>>,
}

#[derive(Resource)]
pub(super) struct McpStatus {
    pub(super) started_at: Instant,
    pub(super) calls: u64,
    pub(super) port: Option<u16>,
}

/// A reply the dispatcher could not produce within one frame.
pub(super) enum Deferred {
    WaitGeneration {
        target: u64,
        deadline: Instant,
        started: Instant,
        resumed: bool,
    },
    Screenshot {
        rx: Mutex<Receiver<Result<Vec<u8>, String>>>,
        path: PathBuf,
        inline: bool,
        deadline: Instant,
    },
    Restart {
        ticket: u64,
        deadline: Instant,
        label: &'static str,
    },
    Maze {
        ticket: u64,
        deadline: Instant,
    },
}

pub(super) struct PendingReply {
    pub(super) reply: Sender<ToolResult>,
    pub(super) deferred: Deferred,
}

#[derive(Resource, Default)]
pub(super) struct PendingReplies(pub(super) Vec<PendingReply>);

impl Plugin for McpPlugin {
    fn build(&self, app: &mut App) {
        let (inbox, port) = match self.port {
            Some(requested) => match server::spawn_listener(requested) {
                Ok((rx, port)) => {
                    info!(
                        "mcp: listening on {}:{port} (bridge: cargo run --bin bioscape-mcp)",
                        bioscape::mcp::HOST
                    );
                    (Some(Mutex::new(rx)), Some(port))
                }
                Err(e) => {
                    warn!("mcp: cannot bind port {requested} ({e}); MCP control disabled");
                    (None, None)
                }
            },
            None => {
                info!("mcp: disabled");
                (None, None)
            }
        };
        app.insert_resource(McpServer { inbox })
            .insert_resource(McpStatus {
                started_at: Instant::now(),
                calls: 0,
                port,
            })
            .init_resource::<PendingReplies>()
            .add_systems(
                Update,
                (
                    tools::mcp_dispatch
                        .before(super::restart_simulation)
                        .before(super::toggle_maze_world),
                    view::camera_follow
                        .after(tools::mcp_dispatch)
                        .before(super::update_orbit_camera_transform),
                    tools::mcp_resolve_pending
                        .after(super::restart_simulation)
                        .after(super::toggle_maze_world),
                ),
            );
    }
}
