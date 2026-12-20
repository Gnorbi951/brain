//! Protocol round trips against a real server running the tiny fixture model.

use brain_server::{Config, serve};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// A viewer directory with just an index page, so these tests do not depend on the real viewer.
fn viewer_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-viewer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("index.html"), "<!doctype html><title>test</title>").unwrap();
    dir
}

async fn start(token: Option<&str>) -> (SocketAddr, JoinHandle<anyhow::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = Config {
        model: repo("crates/engine/tests/fixtures/tiny_pathway.toml"),
        viewer_dir: viewer_dir(),
        lan: false,
        token: token.map(Into::into),
    };
    (addr, tokio::spawn(serve(cfg, listener)))
}

async fn connect(addr: SocketAddr) -> Ws {
    let (ws, _) = timeout(
        Duration::from_secs(30),
        connect_async(format!("ws://{addr}/ws")),
    )
    .await
    .expect("connect timed out")
    .unwrap();
    ws
}

/// The next text message, parsed.
async fn next_json(ws: &mut Ws) -> Value {
    loop {
        let msg = timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("no message within 10 s")
            .expect("socket closed")
            .unwrap();
        if let Message::Text(t) = msg {
            return serde_json::from_str(&t).unwrap();
        }
    }
}

async fn next_frame(ws: &mut Ws) -> Value {
    loop {
        let v = next_json(ws).await;
        if v["type"] == "frame" {
            return v;
        }
    }
}

async fn send(ws: &mut Ws, text: &str) {
    ws.send(Message::Text(text.into())).await.unwrap();
}

/// Connects and reads `hello`.
async fn client(addr: SocketAddr) -> (Ws, Value) {
    let mut ws = connect(addr).await;
    let hello = next_json(&mut ws).await;
    assert_eq!(hello["type"], "hello", "{hello}");
    (ws, hello)
}

const FLASH: &str = r#"{"type":"flash","az_deg":5,"el_deg":0,"width_deg":4,"length_deg":10,"orientation_deg":0,"contrast":1,"duration_ms":100}"#;

#[tokio::test]
async fn hello_then_frames() {
    let (addr, _server) = start(None).await;
    let (mut ws, hello) = client(addr).await;
    assert_eq!(hello["populations"].as_array().unwrap().len(), 4);
    assert!(!hello["provenance"].as_array().unwrap().is_empty());
    let mut last = -1.0;
    for _ in 0..3 {
        let t = next_frame(&mut ws).await["t_ms"].as_f64().unwrap();
        assert!(t > last, "{t} after {last}");
        last = t;
    }
}

#[tokio::test]
async fn flash_produces_latency() {
    let (addr, _server) = start(None).await;
    let (mut ws, hello) = client(addr).await;
    let lgn = hello["populations"]
        .as_array()
        .unwrap()
        .iter()
        .position(|p| p["name"] == "lgn_relay")
        .unwrap();
    send(&mut ws, r#"{"type":"speed","value":1}"#).await;
    // a latency needs 200 ms of baseline before the flash
    while next_frame(&mut ws).await["t_ms"].as_f64().unwrap() < 200.0 {}
    send(&mut ws, FLASH).await;
    loop {
        let f = next_frame(&mut ws).await;
        let Some(onset) = f["flash"]["t_ms"].as_f64() else {
            continue;
        };
        if !f["latencies_ms"][lgn].is_null() {
            break;
        }
        assert!(
            f["t_ms"].as_f64().unwrap() < onset + 300.0,
            "no lgn_relay latency 300 ms after the flash: {f}"
        );
    }
}

#[tokio::test]
async fn pause_stops_time_play_resumes() {
    let (addr, _server) = start(None).await;
    let (mut ws, _) = client(addr).await;
    next_frame(&mut ws).await;
    send(&mut ws, r#"{"type":"pause"}"#).await;
    // frames already in flight may arrive; after them, nothing for 500 ms
    let mut paused_at = 0.0;
    while let Ok(Some(Ok(Message::Text(t)))) = timeout(Duration::from_millis(500), ws.next()).await
    {
        paused_at = serde_json::from_str::<Value>(&t).unwrap()["t_ms"]
            .as_f64()
            .unwrap_or(paused_at);
    }
    send(&mut ws, r#"{"type":"play"}"#).await;
    // first the new state (still at the paused time), then time moves on; no frame within 10 s panics
    while next_frame(&mut ws).await["t_ms"].as_f64().unwrap() <= paused_at {}
}

#[tokio::test]
async fn play_state_reaches_other_and_new_clients() {
    let (addr, _server) = start(None).await;
    let (mut a, _) = client(addr).await;
    let (mut b, _) = client(addr).await;
    next_frame(&mut b).await;
    send(&mut a, r#"{"type":"speed","value":0.1}"#).await;
    send(&mut a, r#"{"type":"pause"}"#).await;
    // the other viewer is told, although no more model time passes
    let deadline = Instant::now() + Duration::from_secs(5);
    let paused = loop {
        let f = next_frame(&mut b).await;
        if f["playing"] == false {
            break f;
        }
        assert!(Instant::now() < deadline, "no frame saying paused: {f}");
    };
    // a viewer that connects while paused gets the current state right after hello
    let (mut c, _) = client(addr).await;
    let f = next_frame(&mut c).await;
    assert_eq!(f["playing"], false, "{f}");
    assert_eq!(f["t_ms"], paused["t_ms"], "{f}");
    assert_eq!(f["speed"]["requested"], 0.1, "{f}");
    send(&mut a, r#"{"type":"play"}"#).await;
    while next_frame(&mut c).await["playing"] != true {}
}

#[tokio::test]
async fn hello_latency_windows_carry_status_and_note() {
    let (addr, _server) = start(None).await;
    let (_ws, hello) = client(addr).await;
    let w = &hello["latency_windows"][0];
    assert_eq!(w["source"], "test fixture", "{w}");
    assert_eq!(w["status"], "assumption", "{w}");
    assert_eq!(w["note"], "test window", "{w}");
}

#[tokio::test]
async fn rejects_cross_origin_websocket() {
    let (addr, _server) = start(None).await;
    let from = |origin: &str| {
        let mut req = format!("ws://{addr}/ws").into_client_request().unwrap();
        req.headers_mut().insert("origin", origin.parse().unwrap());
        req
    };
    // any web page the user has open could otherwise drive the engine
    match connect_async(from("http://evil.example")).await {
        Err(tokio_tungstenite::tungstenite::Error::Http(r)) => assert_eq!(r.status(), 403),
        other => panic!("expected 403, got {:?}", other.map(|_| ())),
    }
    let (mut ws, _) = connect_async(from(&format!("http://{addr}")))
        .await
        .unwrap();
    assert_eq!(next_json(&mut ws).await["type"], "hello");
}

#[tokio::test]
async fn reset_restarts_time() {
    let (addr, _server) = start(None).await;
    let (mut ws, _) = client(addr).await;
    send(&mut ws, r#"{"type":"speed","value":1}"#).await;
    while next_frame(&mut ws).await["t_ms"].as_f64().unwrap() < 200.0 {}
    // a frame's t_ms is the end of its batch, and at speed 1 a batch is exactly 50 ms
    send(&mut ws, r#"{"type":"speed","value":0.1}"#).await;
    send(&mut ws, r#"{"type":"reset"}"#).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while next_frame(&mut ws).await["t_ms"].as_f64().unwrap() >= 50.0 {
        assert!(
            Instant::now() < deadline,
            "no frame with t_ms < 50 after reset"
        );
    }
}

#[tokio::test]
async fn rejects_invalid_controls() {
    let (addr, _server) = start(None).await;
    let (mut a, _) = client(addr).await;
    let (mut b, _) = client(addr).await;
    let mut t_b = next_frame(&mut b).await["t_ms"].as_f64().unwrap();
    for bad in [
        "not json",
        r#"{"type":"speed","value":NaN}"#,
        &FLASH.replace(r#""contrast":1"#, r#""contrast":7"#),
    ] {
        send(&mut a, bad).await;
        let reply = loop {
            let v = next_json(&mut a).await;
            if v["type"] != "frame" {
                break v;
            }
        };
        assert_eq!(reply["type"], "error", "{bad}: {reply}");
        let t = next_frame(&mut b).await["t_ms"].as_f64().unwrap();
        assert!(t > t_b, "B's frames stopped: {t} after {t_b}");
        t_b = t;
    }
    let _ = a.send(Message::Text("x".repeat(5 * 1024).into())).await;
    let closed = timeout(Duration::from_secs(10), async {
        loop {
            match a.next().await {
                None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
                Some(Ok(_)) => {}
            }
        }
    })
    .await;
    assert!(closed.is_ok(), "a 5 KiB message did not close the socket");
    for _ in 0..2 {
        let t = next_frame(&mut b).await["t_ms"].as_f64().unwrap();
        assert!(t > t_b, "B's frames stopped: {t} after {t_b}");
        t_b = t;
    }
}

#[tokio::test]
async fn slow_client_does_not_stall_others() {
    let (addr, _server) = start(None).await;
    let (mut a, _) = client(addr).await;
    let (mut b, _) = client(addr).await;
    send(&mut b, r#"{"type":"speed","value":1}"#).await;
    // A reads nothing for 3 s; B must keep getting frames
    let start = Instant::now();
    let mut last = Instant::now();
    let mut t_b = 0.0;
    while start.elapsed() < Duration::from_secs(3) {
        t_b = next_frame(&mut b).await["t_ms"].as_f64().unwrap();
        assert!(
            last.elapsed() < Duration::from_millis(500),
            "B waited {:?} for a frame",
            last.elapsed()
        );
        last = Instant::now();
    }
    // then A reaches fresh frames instead of replaying everything it missed
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let t_a = next_frame(&mut a).await["t_ms"].as_f64().unwrap();
        if (t_a - t_b).abs() < 1000.0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "A still at {t_a} ms, B was at {t_b} ms"
        );
    }
}

/// Status code of a plain GET.
async fn get_status(addr: SocketAddr, path: &str) -> u16 {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut buf = String::new();
    timeout(Duration::from_secs(30), s.read_to_string(&mut buf))
        .await
        .unwrap()
        .unwrap();
    buf.split(' ').nth(1).unwrap().parse().unwrap()
}

#[tokio::test]
async fn lan_requires_token() {
    let token = "0123456789abcdef0123456789abcdef";
    let (addr, _server) = start(Some(token)).await;
    assert_eq!(get_status(addr, "/").await, 401);
    assert_eq!(get_status(addr, "/?k=wrong").await, 401);
    assert_eq!(get_status(addr, &format!("/?k={token}")).await, 200);
    match connect_async(format!("ws://{addr}/ws")).await {
        Err(tokio_tungstenite::tungstenite::Error::Http(r)) => assert_eq!(r.status(), 401),
        other => panic!("expected 401, got {:?}", other.map(|_| ())),
    }
    let (mut ws, _) = connect_async(format!("ws://{addr}/ws?k={token}"))
        .await
        .unwrap();
    assert_eq!(next_json(&mut ws).await["type"], "hello");
}

#[test]
fn startup_failure_exits_nonzero() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_brain"))
        .args(["--model", "missing.toml", "--port", "0"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("missing.toml"), "{stderr}");
}
