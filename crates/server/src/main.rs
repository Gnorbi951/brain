//! `brain [--model models/visual_pathway.toml] [--port 8650] [--lan] [--viewer viewer]`
//!
//! Serves the live simulation on 127.0.0.1; with `--lan`, on every interface, protected by a random token
//! that the printed link carries. The server never touches the firewall.

use brain_server::{Config, serve};
use std::net::{Ipv4Addr, UdpSocket};
use std::path::PathBuf;

const USAGE: &str = "usage: brain [--model <file.toml>] [--port <n>] [--lan] [--viewer <dir>]";

/// The address this machine uses on its LAN: the local side of a UDP socket "connected" to a private
/// address. Connecting a UDP socket sends no packet.
fn lan_ip() -> Option<std::net::IpAddr> {
    let s = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    s.connect("10.255.255.255:1").ok()?;
    Some(s.local_addr().ok()?.ip())
}

fn token() -> anyhow::Result<String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).map_err(|e| anyhow::anyhow!("no random source: {e}"))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

async fn run() -> anyhow::Result<()> {
    let (mut model, mut port, mut lan, mut viewer) = (
        PathBuf::from("models/visual_pathway.toml"),
        8650u16,
        false,
        PathBuf::from("viewer"),
    );
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| anyhow::anyhow!("{a} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--model" => model = value()?.into(),
            "--port" => port = value()?.parse()?,
            "--viewer" => viewer = value()?.into(),
            "--lan" => lan = true,
            _ => anyhow::bail!("unknown argument {a}\n{USAGE}"),
        }
    }
    let token = lan.then(token).transpose()?;
    let bind = if lan {
        Ipv4Addr::UNSPECIFIED
    } else {
        Ipv4Addr::LOCALHOST
    };
    let listener = tokio::net::TcpListener::bind((bind, port)).await?;
    let port = listener.local_addr()?.port();
    match &token {
        Some(k) => {
            let host = lan_ip().map_or("<this machine's LAN address>".into(), |ip| ip.to_string());
            println!(
                "serving {} on the LAN: http://{host}:{port}/?k={k}",
                model.display()
            );
            println!(
                "(the firewall must allow TCP port {port} from your LAN; this program does not change it)"
            );
        }
        None => println!("serving {}: http://127.0.0.1:{port}/", model.display()),
    }
    serve(
        Config {
            model,
            viewer_dir: viewer,
            lan,
            token,
        },
        listener,
    )
    .await
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("brain: {e:#}");
        std::process::exit(1);
    }
}
