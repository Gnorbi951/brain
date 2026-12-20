//! Layer 7: the real viewer in headless Chrome, driven over the DevTools protocol, against a real server
//! running the tiny fixture model. Skipped (with a message) when no Chrome is installed.

use brain_server::{Config, serve};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// `$CHROME`, else the first of chromium, google-chrome, google-chrome-stable on PATH.
fn find_chrome() -> Option<PathBuf> {
    if let Some(c) = std::env::var_os("CHROME").filter(|c| !c.is_empty()) {
        return Some(c.into());
    }
    let path = std::env::var_os("PATH")?;
    ["chromium", "google-chrome", "google-chrome-stable"]
        .iter()
        .flat_map(|name| std::env::split_paths(&path).map(move |d| d.join(name)))
        .find(|p| p.is_file())
}

/// A temporary directory holding only the viewer page: no `data/`, so no 3D anatomy, as on a fresh clone.
fn viewer_without_anatomy(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-smoke-viewer-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(repo("viewer/index.html"), dir.join("index.html")).unwrap();
    dir
}

fn start(viewer_dir: &Path, listener: TcpListener) -> JoinHandle<anyhow::Result<()>> {
    tokio::spawn(serve(
        Config {
            model: repo("crates/engine/tests/fixtures/tiny_pathway.toml"),
            viewer_dir: viewer_dir.to_path_buf(),
            lan: false,
            token: None,
        },
        listener,
    ))
}

/// Headless Chrome; killed when dropped, even when a test fails.
struct Browser {
    child: Child,
    dir: PathBuf,
}

impl Drop for Browser {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// One DevTools session attached to the browser's page.
struct Cdp {
    ws: Ws,
    next: u64,
    session: String,
}

impl Cdp {
    async fn call(&mut self, method: &str, params: Value) -> Value {
        call(
            &mut self.ws,
            &mut self.next,
            Some(&self.session),
            method,
            params,
        )
        .await
    }

    async fn eval(&mut self, expr: &str) -> Value {
        let r = self
            .call(
                "Runtime.evaluate",
                json!({"expression": expr, "returnByValue": true}),
            )
            .await;
        r["result"]["value"].clone()
    }

    async fn state(&mut self) -> Value {
        let s = self.eval("JSON.stringify(window.__brain ?? null)").await;
        serde_json::from_str(s.as_str().unwrap_or("null")).unwrap()
    }

    /// Polls the page expression `expr` every 250 ms until it is `true`; panics after `secs`.
    async fn wait_true(&mut self, secs: u64, what: &str, expr: &str) {
        let deadline = Instant::now() + Duration::from_secs(secs);
        while self.eval(expr).await != true {
            assert!(Instant::now() < deadline, "{what} not reached in {secs} s");
            sleep(Duration::from_millis(250)).await;
        }
    }

    /// Polls `window.__brain` every 250 ms until `ok` holds; panics with the last state after `secs`.
    async fn wait_for(&mut self, secs: u64, what: &str, ok: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            let s = self.state().await;
            if ok(&s) {
                return s;
            }
            assert!(
                Instant::now() < deadline,
                "{what} not reached in {secs} s; last state {s}"
            );
            sleep(Duration::from_millis(250)).await;
        }
    }
}

async fn call(
    ws: &mut Ws,
    next: &mut u64,
    session: Option<&str>,
    method: &str,
    params: Value,
) -> Value {
    *next += 1;
    let id = *next;
    let mut msg = json!({"id": id, "method": method, "params": params});
    if let Some(s) = session {
        msg["sessionId"] = json!(s);
    }
    ws.send(Message::Text(msg.to_string().into()))
        .await
        .unwrap();
    loop {
        let m = timeout(Duration::from_secs(20), ws.next())
            .await
            .unwrap_or_else(|_| panic!("no reply to {method}"))
            .unwrap()
            .unwrap();
        if let Message::Text(t) = m {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["id"] == id {
                assert!(v.get("error").is_none(), "{method}: {v}");
                return v["result"].clone();
            }
        }
    }
}

/// Launches headless Chrome with the flags the plan names and attaches to its page.
async fn open_browser(chrome: &Path, tag: &str) -> (Browser, Cdp) {
    let dir = std::env::temp_dir().join(format!("brain-smoke-chrome-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let child = Command::new(chrome)
        .args([
            "--headless=new",
            "--remote-debugging-port=0",
            &format!("--user-data-dir={}", dir.display()),
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--no-first-run",
            "--no-default-browser-check",
            // CI runners often cannot give Chrome its sandbox; this browser only opens a local test page
            "--no-sandbox",
            "about:blank",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let browser = Browser {
        child,
        dir: dir.clone(),
    };
    let port_file = dir.join("DevToolsActivePort");
    let deadline = Instant::now() + Duration::from_secs(20);
    let (port, path) = loop {
        if let Ok(s) = std::fs::read_to_string(&port_file)
            && let [port, path, ..] = s.lines().collect::<Vec<_>>()[..]
        {
            break (port.to_string(), path.to_string());
        }
        assert!(
            Instant::now() < deadline,
            "Chrome did not open its DevTools port"
        );
        sleep(Duration::from_millis(50)).await;
    };
    let (mut ws, _) = connect_async(format!("ws://127.0.0.1:{port}{path}"))
        .await
        .unwrap();
    let mut next = 0;
    let deadline = Instant::now() + Duration::from_secs(20);
    let target = loop {
        let targets = call(&mut ws, &mut next, None, "Target.getTargets", json!({})).await;
        if let Some(t) = targets["targetInfos"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["type"] == "page")
        {
            break t["targetId"].clone();
        }
        assert!(Instant::now() < deadline, "Chrome has no page");
        sleep(Duration::from_millis(100)).await;
    };
    let attached = call(
        &mut ws,
        &mut next,
        None,
        "Target.attachToTarget",
        json!({"targetId": target, "flatten": true}),
    )
    .await;
    let session = attached["sessionId"].as_str().unwrap().to_string();
    (browser, Cdp { ws, next, session })
}

fn live(s: &Value) -> bool {
    s["connected"] == true
        && s["frames"].as_u64() >= Some(5)
        && s["spikesDrawn"].as_u64() >= Some(1)
}

#[tokio::test]
async fn viewer_loads_connects_and_renders_activity() {
    let Some(chrome) = find_chrome() else {
        println!("skipped: no Chrome");
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let _server = start(&viewer_without_anatomy("load"), listener);
    let (_browser, mut cdp) = open_browser(&chrome, "load").await;
    cdp.call("Page.navigate", json!({"url": format!("http://{addr}/")}))
        .await;
    let s = cdp
        .wait_for(30, "connected, 5 frames and a drawn spike", live)
        .await;
    assert_eq!(s["anatomy"], false, "{s}");
    let text = cdp.eval("document.body.innerText").await;
    let text = text.as_str().unwrap();
    assert!(!text.contains("Could not load"), "{text}");
    assert!(text.contains("run anatomy/fetch_and_build.sh"), "{text}");
    // the fixture's window is an assumption: it must not be called published, and its note shows
    let lat = cdp.eval("document.getElementById('lat').textContent").await;
    let lat = lat.as_str().unwrap();
    assert!(lat.contains("expected 20–60 ms · test fixture"), "{lat}");
    assert!(lat.contains("assumption · test window"), "{lat}");
    assert!(!lat.contains("published"), "{lat}");
}

/// Another viewer, without a browser.
async fn remote(addr: SocketAddr, text: &str) -> Ws {
    let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
    ws.send(Message::Text(text.into())).await.unwrap();
    ws
}

#[tokio::test]
async fn viewer_follows_pause_from_another_viewer() {
    let Some(chrome) = find_chrome() else {
        println!("skipped: no Chrome");
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let _server = start(&viewer_without_anatomy("pause"), listener);
    let (_browser, mut cdp) = open_browser(&chrome, "pause").await;
    cdp.call("Page.navigate", json!({"url": format!("http://{addr}/")}))
        .await;
    cdp.wait_for(30, "connected, 5 frames and a drawn spike", live)
        .await;
    let _other = remote(addr, r#"{"type":"pause"}"#).await;
    let paused = "document.getElementById('play').textContent === '▶'";
    cdp.wait_true(10, "the play button showing paused", paused)
        .await;
    // a page loaded while paused shows where time stopped, not t = 0
    cdp.call("Page.reload", json!({})).await;
    let reloaded = format!(
        "window.__brain.frames > 0 && {paused} && document.getElementById('tnow').textContent !== 't = 0.0 ms'"
    );
    cdp.wait_true(10, "the reloaded page showing the paused time", &reloaded)
        .await;
}

#[tokio::test]
async fn spike_buffer_stays_inside_the_raster_window_without_drawing() {
    let Some(chrome) = find_chrome() else {
        println!("skipped: no Chrome");
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let _server = start(&viewer_without_anatomy("hidden"), listener);
    let (_browser, mut cdp) = open_browser(&chrome, "hidden").await;
    // a hidden tab gets no animation frames, but its socket keeps delivering spikes
    cdp.call("Page.enable", json!({})).await;
    cdp.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source": "window.requestAnimationFrame = () => 0;"}),
    )
    .await;
    cdp.call("Page.navigate", json!({"url": format!("http://{addr}/")}))
        .await;
    cdp.wait_for(30, "the first frame", |s| s["frames"].as_u64() >= Some(1))
        .await;
    let _other = remote(addr, r#"{"type":"speed","value":1}"#).await;
    let s = cdp
        .wait_for(30, "60 frames", |s| s["frames"].as_u64() >= Some(60))
        .await;
    assert_eq!(s["spikesDrawn"], 0, "the page drew: not a hidden tab");
    assert!(s["spikeSpanMs"].as_f64().unwrap() <= 250.0, "{s}");
}

#[tokio::test]
#[ignore = "slow: needs the built anatomy (anatomy/fetch_and_build.sh) and the three.js CDN"]
async fn tapped_region_fades_back() {
    let Some(chrome) = find_chrome() else {
        println!("skipped: no Chrome");
        return;
    };
    let viewer = repo("viewer");
    if !viewer.join("data/brain.json").is_file() {
        println!("skipped: anatomy not built");
        return;
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let _server = start(&viewer, listener);
    let (_browser, mut cdp) = open_browser(&chrome, "tap").await;
    cdp.call(
        "Emulation.setDeviceMetricsOverride",
        json!({"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": false}),
    )
    .await;
    cdp.call("Page.navigate", json!({"url": format!("http://{addr}/")}))
        .await;
    cdp.wait_for(90, "the 3D anatomy", |s| s["anatomy"] == true)
        .await;
    sleep(Duration::from_millis(1500)).await; // the camera's opening move
    let mut hit = false;
    'grid: for y in (250..=600).step_by(70) {
        for x in (350..=950).step_by(75) {
            for kind in ["mousePressed", "mouseReleased"] {
                cdp.call(
                    "Input.dispatchMouseEvent",
                    json!({"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}),
                )
                .await;
            }
            let pick = cdp
                .eval("document.getElementById('pick').textContent")
                .await;
            if pick
                .as_str()
                .unwrap_or("")
                .contains("not simulated in this model")
            {
                hit = true;
                break 'grid;
            }
        }
    }
    assert!(hit, "no tap hit a region the model does not simulate");
    // software rendering draws about 2 frames a second, so wait for frames rather than for fixed times
    let lit = "window.__brain.litUnsimulated.length";
    cdp.wait_true(5, "the tap lighting the region", &format!("{lit} > 0"))
        .await;
    cdp.wait_true(
        10,
        "the highlight fading (it takes 1.5 s)",
        &format!("{lit} === 0"),
    )
    .await;
}

#[tokio::test]
async fn viewer_reconnects_after_restart() {
    let Some(chrome) = find_chrome() else {
        println!("skipped: no Chrome");
        return;
    };
    let viewer = viewer_without_anatomy("restart");
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let server = start(&viewer, listener);
    let (_browser, mut cdp) = open_browser(&chrome, "restart").await;
    cdp.call("Page.navigate", json!({"url": format!("http://{addr}/")}))
        .await;
    cdp.wait_for(30, "the first connection", live).await;

    server.abort();
    let _ = server.await; // dropped: the listener is closed and every client is disconnected
    let s = cdp
        .wait_for(10, "the page noticing the server stopped", |s| {
            s["connected"] == false
        })
        .await;
    let before = s["frames"].as_u64().unwrap();

    let _server = start(&viewer, TcpListener::bind(addr).await.unwrap());
    cdp.wait_for(15, "frames from the restarted server", |s| {
        s["connected"] == true && s["frames"].as_u64() > Some(before)
    })
    .await;
}
