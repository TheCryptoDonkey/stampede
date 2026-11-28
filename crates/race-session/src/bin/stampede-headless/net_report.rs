//! `stampede-headless net-report`: join a room as a bot, play for a set time and
//! print one JSON line of what the link and the host's loop did.
//!
//! The numbers come from `race_session::netreport`. This file only joins, plays
//! and prints. The line holds numbers and the path kind; the room's address,
//! code and token, and the identity used, are never in it.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use race_core::{bot_input, BotLevel, Input, RacePhase};
use race_session::{
    ClientNetEvent, ClientPhase, ClientSession, ClientTransport, LinkPath, LinkStats, QuicClient,
};
use serde_json::json;

pub const HELP: &str = "stampede-headless net-report --test-identity (--addr IP:PORT --token TOKEN | --code CODE [--relay wss://URL]...) [--seconds 300]

  Joins the room as a bot, plays for --seconds once seated (default 300, at most 3600) and prints
  one JSON line: round trip, packets lost, snapshot gaps and jitter, snapshots missing, and the
  time from sending an input to the first snapshot that acknowledges it. The line has no room
  address, code, token or identity. It uses a throwaway test identity, so --test-identity is required.
  --addr and --token  join a host at a known address (a LAN or localhost room)
  --code              join by room code over the relays (--relay replaces the default list)
  Ctrl-C ends the run early and still prints the line.";

/// How long to wait to be seated before giving up.
const JOIN_LIMIT: Duration = Duration::from_secs(20);
/// How often the link statistics are read.
const LINK_EVERY: Duration = Duration::from_secs(1);
/// The bot polls this often: arrival times are only as fine as this.
const POLL: Duration = Duration::from_millis(1);

enum Target {
    Addr(SocketAddr, String),
    Code(String),
}

pub struct Options {
    target: Target,
    relays: Vec<String>,
    seconds: f64,
}

pub fn parse(input: impl IntoIterator<Item = String>) -> Result<Option<Options>, String> {
    let mut addr = None;
    let mut token = None;
    let mut code = None;
    let mut relays = Vec::new();
    let mut seconds = 300.0;
    let mut test_identity = false;
    let mut input = input.into_iter();
    while let Some(flag) = input.next() {
        let mut value = |name: &str| {
            input
                .next()
                .ok_or_else(|| format!("Missing value for {name}"))
        };
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--test-identity" => test_identity = true,
            "--addr" => {
                let text = value("--addr")?;
                addr = Some(
                    text.parse::<SocketAddr>()
                        .map_err(|_| format!("Invalid value for --addr: {text}"))?,
                );
            }
            "--token" => token = Some(value("--token")?),
            "--code" => code = Some(value("--code")?),
            "--relay" => relays.push(super::parse_relay(&value("--relay")?)?),
            "--seconds" => {
                let text = value("--seconds")?;
                seconds = text
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid value for --seconds: {text}"))?;
            }
            other => {
                return Err(format!(
                    "Unknown option for net-report: {other} (see net-report --help)"
                ))
            }
        }
    }
    if !test_identity {
        return Err("net-report joins with a throwaway test identity; pass --test-identity".into());
    }
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 3600.0 {
        return Err("Use --seconds greater than 0 and at most 3600".into());
    }
    let target = match (addr, token, code) {
        (Some(addr), Some(token), None) => Target::Addr(addr, token),
        (None, None, Some(code)) => Target::Code(code),
        _ => return Err("Join with --addr and --token together, or with --code alone".into()),
    };
    if !relays.is_empty() && !matches!(target, Target::Code(_)) {
        return Err("--relay goes with --code".into());
    }
    Ok(Some(Options {
        target,
        relays,
        seconds,
    }))
}

/// The QUIC link, with the way it reached the host copied out for the report.
struct Probe {
    inner: QuicClient,
    path: Arc<Mutex<Option<LinkPath>>>,
}

impl ClientTransport for Probe {
    fn poll(&mut self) -> Option<ClientNetEvent> {
        let event = self.inner.poll();
        if let Some(path) = self.inner.link_path() {
            *self.path.lock().unwrap() = Some(path);
        }
        event
    }
    fn send_reliable(&mut self, bytes: Vec<u8>) {
        self.inner.send_reliable(bytes);
    }
    fn send_lossy(&mut self, bytes: Vec<u8>) {
        self.inner.send_lossy(bytes);
    }
    fn rtt_ms(&self) -> Option<u32> {
        self.inner.rtt_ms()
    }
    fn link_stats(&self) -> Option<LinkStats> {
        self.inner.link_stats()
    }
    fn close(&mut self) {
        self.inner.close();
    }
}

fn path_name(path: Option<LinkPath>) -> &'static str {
    match path {
        Some(LinkPath::Lan) => "lan",
        Some(LinkPath::Direct) => "direct",
        Some(LinkPath::Bluetooth) => "bluetooth",
        Some(LinkPath::Local) => "local",
        None => "unknown",
    }
}

/// The bot's controls: the native bot, driven from the client's own view.
fn controls(client: &ClientSession) -> Input {
    match client.view() {
        Some(view)
            if view.world.phase == RacePhase::Racing && view.you < view.world.racers.len() =>
        {
            bot_input(&view.world, view.you, BotLevel::Normal)
        }
        _ => Input::default(),
    }
}

pub fn run(options: Options) -> Result<(), String> {
    let identity = super::signed_test_identity()?;
    let handle = match &options.target {
        Target::Addr(addr, token) => {
            let net = race_session::net_config(std::env::temp_dir()).lan_only();
            decented_net::join_addr(&net, &identity, *addr, token)
        }
        Target::Code(code) => {
            let mut net = race_session::net_config(std::env::temp_dir());
            if !options.relays.is_empty() {
                net.relays = options.relays.clone();
                net.relay_fallback = false;
            }
            decented_net::join(&net, &identity, code)
        }
    };
    let path = Arc::new(Mutex::new(None));
    let mut client = ClientSession::new(
        Box::new(Probe {
            inner: QuicClient::new(handle),
            path: path.clone(),
        }),
        "Net report bot",
        0,
    );
    client.record_net();
    ctrlc::set_handler(|| super::STOP.store(true, std::sync::atomic::Ordering::Relaxed))
        .map_err(|e| format!("Cannot watch for SIGTERM and SIGINT: {e}"))?;

    let begin = Instant::now();
    let mut seated: Option<Instant> = None;
    let mut last_link: Option<Instant> = None;
    let mut readied = false;
    let mut rematch_readied = false;
    let mut ended = "time";
    loop {
        let now = begin.elapsed().as_millis() as u64;
        client.update(now, controls(&client));
        match client.phase() {
            ClientPhase::Connecting(_) => {
                if begin.elapsed() > JOIN_LIMIT {
                    client.leave();
                    return Err("Could not join the room in time".into());
                }
            }
            ClientPhase::Failed(why) => return Err(format!("Could not join the room: {why}")),
            ClientPhase::Closed(why) if seated.is_none() => {
                return Err(format!("The room refused the join: {why}"))
            }
            ClientPhase::Closed(_) => {
                ended = "closed";
                break;
            }
            ClientPhase::HostLeft => {
                ended = "host_left";
                break;
            }
            ClientPhase::Disconnected(_) => {
                ended = "disconnected";
                break;
            }
            ClientPhase::Lobby | ClientPhase::Racing | ClientPhase::Results => {}
        }
        let phase = client.phase().clone();
        if !matches!(phase, ClientPhase::Connecting(_)) {
            let seated_at = *seated.get_or_insert_with(Instant::now);
            if last_link.is_none_or(|at| at.elapsed() >= LINK_EVERY) {
                last_link = Some(Instant::now());
                let stats = client.link_stats();
                if let Some(c) = client.net_collector() {
                    c.on_link(stats);
                }
            }
            if seated_at.elapsed().as_secs_f64() >= options.seconds {
                break;
            }
        }
        // Stay in the room: ready up in each lobby, and for each rematch.
        match phase {
            ClientPhase::Lobby => {
                rematch_readied = false;
                if !readied {
                    readied = true;
                    client.set_ready(true);
                }
            }
            ClientPhase::Racing => {
                readied = false;
                rematch_readied = false;
            }
            ClientPhase::Results => {
                readied = false;
                if !rematch_readied {
                    rematch_readied = true;
                    client.set_rematch_ready(true);
                }
            }
            _ => {}
        }
        if super::stopped() {
            ended = "interrupted";
            break;
        }
        std::thread::sleep(POLL);
    }
    // The last reading, before leaving takes the link away.
    let stats = client.link_stats();
    let ran = seated.map_or(0.0, |at| at.elapsed().as_secs_f64());
    let summary = {
        let collector = client
            .net_collector()
            .ok_or("The session lost its recorder")?;
        collector.on_link(stats);
        collector.summary()
    };
    let s = client.stats();
    let counters = json!({
        "snapshots": s.snapshots,
        "inputs_sent": s.inputs_sent,
        "last_correction_m": s.last_correction_m,
        "max_correction_m": s.max_correction_m,
        "hard_snaps": s.hard_snaps,
        "interp_frames": s.interp_frames,
        "interp_starved_frames": s.interp_starved_frames,
        "interp_frozen_frames": s.interp_frozen_frames,
        "interp_delay_ms": s.interp_delay_ms,
    });
    let mut report = summary.to_json(ran, path_name(*path.lock().unwrap()), counters);
    report["ended"] = ended.into();
    client.leave();
    super::emit(report);
    std::thread::sleep(Duration::from_millis(50));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_line(line: &str) -> Result<Option<Options>, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn joins_by_address_and_token_or_by_code_and_needs_the_test_identity() {
        let by_addr = parse_line("--test-identity --addr 127.0.0.1:4000 --token abc")
            .unwrap()
            .unwrap();
        assert_eq!(by_addr.seconds, 300.0);
        assert!(matches!(by_addr.target, Target::Addr(..)));
        let by_code = parse_line("--test-identity --code ABCDEF --seconds 10")
            .unwrap()
            .unwrap();
        assert!(matches!(by_code.target, Target::Code(_)) && by_code.seconds == 10.0);
        assert!(parse_line("--help").unwrap().is_none());
        for refused in [
            "--addr 127.0.0.1:4000 --token abc",
            "--test-identity",
            "--test-identity --addr 127.0.0.1:4000",
            "--test-identity --addr 127.0.0.1:4000 --token abc --code ABCDEF",
            "--test-identity --code ABCDEF --seconds 0",
            "--test-identity --code ABCDEF --seconds 3601",
            "--test-identity --addr 127.0.0.1:4000 --token abc --relay wss://relay.example.com",
            "--test-identity --code ABCDEF --bogus",
        ] {
            assert!(parse_line(refused).is_err(), "{refused}");
        }
    }
}
