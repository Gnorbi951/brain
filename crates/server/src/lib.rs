//! The live server: one engine thread runs a [`brain_engine::session::Session`] and streams JSON frames to
//! every connected viewer.

pub mod engine;
pub mod protocol;

use crate::engine::{EngineHandle, sample_neurons, spawn_engine};
use crate::protocol::{Control, error_message, parse_control};
use anyhow::Context;
use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use brain_engine::session::Session;
use brain_engine::{RecordSpec, SimOptions, SpikeRecord, build, load_model};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use tokio::sync::{broadcast, watch};
use tower_http::services::ServeDir;

/// Most neurons a viewer is sent (spec §10 rule 5).
pub const MAX_SAMPLE: u32 = 3000;
/// Largest control message accepted; a bigger one closes the socket.
const MAX_MESSAGE: usize = 4096;

/// What to serve and how.
pub struct Config {
    pub model: PathBuf,
    pub viewer_dir: PathBuf,
    /// Listening on the LAN: a token is then required.
    pub lan: bool,
    /// When set, every request needs `?k=<token>`.
    pub token: Option<String>,
}

struct Shared {
    /// Taken when `serve` stops, which ends the engine thread.
    controls: Mutex<Option<mpsc::Sender<Control>>>,
    frames: broadcast::Sender<Arc<str>>,
    hello: Arc<str>,
    latest: Arc<Mutex<Arc<str>>>,
    /// Changes (closes) when `serve` stops, which ends every client.
    stopped: watch::Receiver<()>,
}

/// Stops the engine and the clients when `serve` returns or is dropped.
struct StopGuard(Arc<Shared>);

impl Drop for StopGuard {
    fn drop(&mut self) {
        self.0.controls.lock().unwrap().take();
    }
}

/// Loads the model, builds it, picks the sample and starts the engine thread.
fn start_engine(model: &Path) -> anyhow::Result<EngineHandle> {
    let model =
        load_model(model).with_context(|| format!("cannot load model {}", model.display()))?;
    let net = build(&model)?;
    let sample = sample_neurons(&net, MAX_SAMPLE);
    let opts = SimOptions {
        record: RecordSpec {
            spikes: SpikeRecord::Neurons(sample.clone()),
            probes: vec![],
        },
        ..Default::default()
    };
    spawn_engine(Session::new(model, net, opts)?, sample)
}

/// Runs the engine and serves the viewer on `listener`: `/ws` streams `hello` and frames and takes
/// controls; every other path is a file under `viewer_dir`. Returns the engine's error if it fails.
pub async fn serve(cfg: Config, listener: tokio::net::TcpListener) -> anyhow::Result<()> {
    anyhow::ensure!(!cfg.lan || cfg.token.is_some(), "LAN mode needs a token");
    let model = cfg.model.clone();
    let engine = tokio::task::spawn_blocking(move || start_engine(&model)).await??;
    let (stop, stopped) = watch::channel(());
    let shared = Arc::new(Shared {
        controls: Mutex::new(Some(engine.controls)),
        frames: engine.frames,
        hello: engine.hello,
        latest: engine.latest,
        stopped,
    });
    let _guard = StopGuard(shared.clone());
    let token: Option<Arc<str>> = cfg.token.map(Into::into);
    let app = Router::new()
        .route("/ws", get(ws))
        .fallback_service(ServeDir::new(&cfg.viewer_dir))
        .with_state(shared)
        .layer(middleware::from_fn_with_state(token, check_token));
    let thread = engine.thread;
    let engine_done = tokio::task::spawn_blocking(move || thread.join());
    let result = tokio::select! {
        r = axum::serve(listener, app) => r.context("server failed"),
        r = engine_done => match r? {
            Ok(r) => r,
            Err(_) => Err(anyhow::anyhow!("engine thread panicked")),
        },
    };
    drop(stop);
    result
}

/// Constant-time comparison, so response timing does not reveal how much of a guess was right.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn check_token(State(token): State<Option<Arc<str>>>, req: Request, next: Next) -> Response {
    if let Some(token) = token {
        let given = req
            .uri()
            .query()
            .and_then(|q| q.split('&').find_map(|kv| kv.strip_prefix("k=")));
        if !given.is_some_and(|k| same(k.as_bytes(), token.as_bytes())) {
            return StatusCode::UNAUTHORIZED.into_response();
        }
    }
    next.run(req).await
}

async fn ws(
    upgrade: WebSocketUpgrade,
    headers: HeaderMap,
    State(shared): State<Arc<Shared>>,
) -> Response {
    // Browsers let any page open a WebSocket to any server, and send its origin: only this server's own page
    // may drive the engine. Clients that are not browsers send no Origin.
    let header = |name| headers.get(name).and_then(|v| v.to_str().ok());
    if let Some(origin) = header(header::ORIGIN)
        && origin.split_once("://").map(|(_, host)| host) != header(header::HOST)
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    upgrade
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |socket| client(socket, shared))
}

/// One viewer: `hello`, the current state, then every frame; a client that falls behind skips to the newest.
async fn client(mut socket: WebSocket, shared: Arc<Shared>) {
    // subscribe before reading the state, so a change in between still arrives as a frame
    let mut frames = shared.frames.subscribe();
    let latest = shared.latest.lock().unwrap().clone();
    let mut stopped = shared.stopped.clone();
    for text in [&shared.hello, &latest] {
        if socket.send(Message::Text((**text).into())).await.is_err() {
            return;
        }
    }
    loop {
        tokio::select! {
            f = frames.recv() => match f {
                Ok(text) => {
                    if socket.send(Message::Text((*text).into())).await.is_err() {
                        return;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => frames = frames.resubscribe(),
                Err(broadcast::error::RecvError::Closed) => return,
            },
            m = socket.recv() => match m {
                Some(Ok(Message::Text(text))) => match parse_control(text.as_str()) {
                    Ok(c) => {
                        if let Some(tx) = &*shared.controls.lock().unwrap() {
                            let _ = tx.send(c);
                        }
                    }
                    Err(e) => {
                        if socket.send(Message::Text(error_message(&e).into())).await.is_err() {
                            return;
                        }
                    }
                },
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return,
                Some(Ok(_)) => {} // binary, ping and pong
            },
            _ = stopped.changed() => return,
        }
    }
}
