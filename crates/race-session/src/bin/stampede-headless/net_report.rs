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

use super::{looks_like_link, shown_option_name};

pub const HELP: &str = "stampede-headless net-report --test-identity (--addr IP:PORT --token TOKEN | --code CODE | --link LINK | --lan) [--relay wss://URL]... [--stun HOST:PORT] [--seconds 300]

  Joins the room as a bot, plays for --seconds once seated (default 300, at most 3600) and prints
  one JSON line: round trip, packets lost, snapshot gaps and jitter, snapshots missing, and the
  time from sending an input to the first snapshot that acknowledges it (the host acknowledges a
  starved tick too, so late or lost inputs on the way up do not show in it). The line has no room
  address, code, token, invite or identity. It uses a throwaway test identity, so --test-identity is required.
  --addr and --token  join a host at a known address (a LAN or localhost room)
  --code              join by room code over the relays
  --link              join a Keep by an invite link (stampede://keep/...), over the relays. The link
                      is a secret: it is never printed. A guest pass is used up by the first run
  --lan               join the first room found on the local network
  --relay             replaces the default relay list for --code or --link
  --stun HOST:PORT    replaces the default address observers for --code or --link (once; [IPv6]:PORT for IPv6)
  Ctrl-C ends the run early and still prints the line.";

/// How long to wait to be seated before giving up.
const JOIN_LIMIT: Duration = Duration::from_secs(20);
/// How often the link statistics are read.
const LINK_EVERY: Duration = Duration::from_secs(1);
/// How long to look for a room on the local network (`--lan`).
const LAN_LIMIT: Duration = Duration::from_secs(10);
/// The bot polls this often: arrival times are only as fine as this.
const POLL: Duration = Duration::from_millis(1);

enum Target {
    Addr(SocketAddr, String),
    Code(String),
    /// A Keep's key and an invite's secret: the two halves of an invite link.
    Link([u8; 32], [u8; 32]),
    Lan,
}

pub struct Options {
    target: Target,
    relays: Vec<String>,
    stun: Option<String>,
    seconds: f64,
}

pub fn parse(input: impl IntoIterator<Item = String>) -> Result<Option<Options>, String> {
    let mut addr = None;
    let mut token = None;
    let mut code = None;
    let mut link = None;
    let mut lan = false;
    let mut relays = Vec::new();
    let mut stun = None;
    let mut seconds = 300.0;
    let mut test_identity = false;
    let mut input = input.into_iter();
    while let Some(flag) = input.next() {
        // A value that looks like an invite link is refused wherever it is not
        // the link's own option, without being shown.
        let mut value = |name: &str| {
            let text = input
                .next()
                .ok_or_else(|| format!("Missing value for {name}"))?;
            if looks_like_link(&text) && name != "--link" {
                return Err(format!("Invalid value for {name}"));
            }
            Ok(text)
        };
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--test-identity" => test_identity = true,
            "--addr" => {
                let text = value("--addr")?;
                addr = Some(
                    text.parse::<SocketAddr>()
                        .map_err(|_| "Invalid value for --addr (use IP:PORT)".to_string())?,
                );
            }
            "--token" => token = Some(value("--token")?),
            "--code" => code = Some(value("--code")?),
            "--link" => {
                // The reason is not passed on: it would quote the link.
                link = Some(
                    race_session::parse_invite_link(&value("--link")?)
                        .map_err(|_| "The invite link could not be read".to_string())?,
                );
            }
            "--lan" => lan = true,
            "--relay" => relays.push(super::parse_relay(&value("--relay")?)?),
            "--stun" => super::set_stun(&mut stun, value("--stun")?)?,
            "--seconds" => {
                let text = value("--seconds")?;
                seconds = text
                    .parse::<f64>()
                    .map_err(|_| "Invalid value for --seconds".to_string())?;
            }
            other => {
                // Only an option's name is shown: a bare or `--link=...` argument may be a link.
                return Err(match shown_option_name(other) {
                    Some(name) => format!("Unknown option for net-report: {name} (see net-report --help)"),
                    None => "Unknown argument for net-report (see net-report --help)".to_string(),
                });
            }
        }
    }
    if !test_identity {
        return Err("net-report joins with a throwaway test identity; pass --test-identity".into());
    }
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 3600.0 {
        return Err("Use --seconds greater than 0 and at most 3600".into());
    }
    let target = match (addr, token, code, link, lan) {
        (Some(addr), Some(token), None, None, false) => Target::Addr(addr, token),
        (None, None, Some(code), None, false) => Target::Code(code),
        (None, None, None, Some((host_key, secret)), false) => Target::Link(host_key, secret),
        (None, None, None, None, true) => Target::Lan,
        _ => {
            return Err(
                "Join with --addr and --token together, or with one of --code, --link or --lan"
                    .into(),
            )
        }
    };
    if (!relays.is_empty() || stun.is_some()) && !matches!(target, Target::Code(_) | Target::Link(..)) {
        return Err("--relay and --stun go with --code or --link".into());
    }
    Ok(Some(Options {
        target,
        relays,
        stun,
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
        Some(LinkPath::Relayed) => "relayed",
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

/// The first room heard on the local network, or why none was.
fn first_nearby_room(net: &decented_net::NetConfig) -> Result<decented_net::LanRoom, String> {
    let mut browser = race_session::browse_nearby(net);
    let begin = Instant::now();
    while begin.elapsed() < LAN_LIMIT && !super::stopped() {
        if let Some(room) = browser.poll().into_iter().next() {
            return Ok(room);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err("No room found on the local network".into())
}

pub fn run(options: Options) -> Result<(), String> {
    super::keep::trace_join();
    let identity = super::signed_test_identity()?;
    ctrlc::set_handler(|| super::STOP.store(true, std::sync::atomic::Ordering::Relaxed))
        .map_err(|e| format!("Cannot watch for SIGTERM and SIGINT: {e}"))?;
    let mut online = race_session::net_config(std::env::temp_dir());
    if !options.relays.is_empty() {
        online.relays = options.relays.clone();
        online.relay_fallback = false;
    }
    if let Some(stun) = options.stun {
        online.stun = vec![stun];
    }
    let link = match &options.target {
        Target::Addr(addr, token) => {
            let net = race_session::net_config(std::env::temp_dir()).lan_only();
            QuicClient::new(decented_net::join_addr(&net, &identity, *addr, token))
        }
        Target::Code(code) => QuicClient::new(decented_net::join(&online, &identity, code)),
        Target::Link(host_key, secret) => {
            race_session::join_invite(&online, &identity, secret, *host_key)
        }
        Target::Lan => {
            let net = race_session::net_config(std::env::temp_dir()).lan_only();
            let room = first_nearby_room(&net)?;
            race_session::join_nearby(&net, &identity, &room)
        }
    };
    let report = play(link, options.seconds)?;
    super::emit(report);
    std::thread::sleep(Duration::from_millis(50));
    Ok(())
}

/// Join over `link`, play as the bot for `seconds` once seated and return the report.
fn play(link: QuicClient, seconds: f64) -> Result<serde_json::Value, String> {
    let path = Arc::new(Mutex::new(None));
    let mut client = ClientSession::new(
        Box::new(Probe {
            inner: link,
            path: path.clone(),
        }),
        "Net report bot",
        0,
    );
    client.record_net();

    let begin = Instant::now();
    let mut seated: Option<Instant> = None;
    let mut first_snapshot_ms = None;
    let mut last_link: Option<Instant> = None;
    let mut readied = false;
    let mut rematch_readied = false;
    let mut ended = "time";
    loop {
        let tick = Instant::now();
        let now = tick.duration_since(begin).as_millis() as u64;
        client.update(now, controls(&client));
        if first_snapshot_ms.is_none() && client.stats().snapshots > 0 {
            first_snapshot_ms = Some(now);
        }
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
            let seated_at = *seated.get_or_insert(tick);
            if last_link.is_none_or(|at| at.elapsed() >= LINK_EVERY) {
                last_link = Some(Instant::now());
                let stats = client.link_stats();
                if let Some(c) = client.net_collector() {
                    c.on_link(stats);
                }
            }
            if seated_at.elapsed().as_secs_f64() >= seconds {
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
    report["time_to_seated_ms"] = seated.map(|at| at.duration_since(begin).as_millis() as u64).into();
    report["first_snapshot_ms"] = first_snapshot_ms.into();
    client.leave();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_line(line: &str) -> Result<Option<Options>, String> {
        parse(line.split_whitespace().map(String::from))
    }

    const HOST_KEY: [u8; 32] = [0xab; 32];
    const SECRET: [u8; 32] = [0x01; 32];

    #[test]
    fn joins_by_invite_link_or_by_lan() {
        let link = race_session::format_invite_link(&HOST_KEY, &SECRET);
        let by_link = parse_line(&format!("--test-identity --link {link} --seconds 10"))
            .unwrap()
            .unwrap();
        assert!(matches!(by_link.target, Target::Link(k, s) if k == HOST_KEY && s == SECRET));
        let with_relay = parse_line(&format!(
            "--test-identity --link {link} --relay wss://relay.example.com"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(with_relay.relays.len(), 1);
        let by_lan = parse_line("--test-identity --lan").unwrap().unwrap();
        assert!(matches!(by_lan.target, Target::Lan));
        for refused in [
            format!("--test-identity --link {link} --lan"),
            format!("--test-identity --link {link} --code ABCDEF"),
            format!("--test-identity --link {link} --addr 127.0.0.1:4000 --token abc"),
            "--test-identity --lan --code ABCDEF".to_string(),
            "--test-identity --lan --relay wss://relay.example.com".to_string(),
        ] {
            let why = parse_line(&refused).err().expect(&refused);
            assert!(!why.contains(&link), "{why}");
        }
    }

    #[test]
    fn a_probe_accepts_one_stun_observer_for_a_room_code() {
        let args = "--test-identity --code ABCDEF --stun [2001:db8::1]:3478";
        assert_eq!(parse_line(args).unwrap().unwrap().stun.as_deref(), Some("[2001:db8::1]:3478"));
        assert_eq!(parse_line(&format!("{args} --stun stun.example:3478")).err().as_deref(), Some("Use --stun only once"));
    }

    #[test]
    fn a_link_never_appears_in_an_error() {
        let link = race_session::format_invite_link(&HOST_KEY, &SECRET);
        let near = &link[..link.len() - 2];
        let secret_hex = "01".repeat(32);
        for line in [
            format!("--test-identity --link {near}"),
            format!("--test-identity --link {link}/extra"),
            format!("--test-identity --link {link} --bogus"),
            format!("--test-identity --link={link}"),
            format!("--test-identity {link}"),
            format!("--test-identity --code {link}"),
            format!("--test-identity --addr {link} --token abc"),
            format!("--test-identity --code ABCDEF --relay {link}"),
            format!("--test-identity --code ABCDEF --stun {link}"),
            format!("--test-identity --code ABCDEF --seconds {link}"),
            "--test-identity --link".to_string(),
        ] {
            let why = parse_line(&line).err().expect(&line);
            for hidden in [&link, &near.to_string(), &secret_hex] {
                assert!(!why.contains(hidden.as_str()), "{line}: {why}");
            }
            assert!(!why.to_ascii_lowercase().contains("://keep/"), "{why}");
        }
        assert_eq!(
            parse_line(&format!("--test-identity --link {near}")).err(),
            Some("The invite link could not be read".to_string())
        );
    }

    /// A Keep in this process, reached through an in-memory relay by the invite
    /// link built the way the Keep builds one, then a few seconds of report.
    #[test]
    fn reports_on_a_room_joined_by_invite_link() {
        use decented_net::relay::FakeRelayHub;
        use race_session::{HostAuthority, HostConfig, HostPhase, QuicHost};
        use std::sync::atomic::{AtomicBool, Ordering};

        let hub = FakeRelayHub::new();
        let stop = Arc::new(AtomicBool::new(false));
        let (told, hear) = std::sync::mpsc::channel();
        let host = {
            let hub = hub.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                let id = super::super::signed_test_identity().unwrap();
                let mut net = race_session::net_config(std::env::temp_dir()).lan_only();
                // A beacon port of its own, so no other test's host is heard.
                net.lan_port = std::net::UdpSocket::bind(("127.0.0.1", 0))
                    .unwrap()
                    .local_addr()
                    .unwrap()
                    .port();
                net.host_has_player = false;
                let room = decented_net::RoomInfo {
                    name: "Link test".into(),
                    max_players: 8,
                };
                let link = QuicHost::new(decented_net::host_with_relay(
                    &net,
                    &id,
                    room,
                    Some(Box::new(hub.client())),
                ));
                link.handle().unwrap().add_invite(SECRET).unwrap();
                // The host listens on an invite's tags a moment after it is added.
                std::thread::sleep(Duration::from_millis(300));
                told.send(race_session::format_invite_link(
                    &id.pubkey().to_bytes(),
                    &SECRET,
                ))
                .unwrap();
                let config = HostConfig {
                    bots: 3,
                    laps: 1,
                    seed: 7,
                    auto_start: false,
                    ..HostConfig::default()
                };
                let mut host = HostAuthority::new_headless(Box::new(link), config);
                let start = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    let now = start.elapsed().as_millis() as u64;
                    host.update(now);
                    let ready: Vec<bool> = host
                        .lobby_view()
                        .seats
                        .iter()
                        .filter(|s| !s.bot)
                        .map(|s| s.ready)
                        .collect();
                    if host.phase() == HostPhase::Lobby
                        && !ready.is_empty()
                        && ready.iter().all(|r| *r)
                    {
                        host.start_race(now);
                    }
                    std::thread::sleep(Duration::from_millis(4));
                }
                host.shutdown();
            })
        };
        let link = hear.recv_timeout(Duration::from_secs(10)).expect("a link");
        let (host_key, secret) = race_session::parse_invite_link(&link).unwrap();
        let mut net = race_session::net_config(std::env::temp_dir()).lan_only();
        net.relay_fallback = false;
        let client = QuicClient::new(decented_net::join_invite_with_relay(
            &net,
            &super::super::signed_test_identity().unwrap(),
            &secret,
            host_key,
            Box::new(hub.client()),
        ));
        let report = play(client, 6.0);
        stop.store(true, Ordering::Relaxed);
        host.join().unwrap();

        let report = report.expect("a report");
        let text = report.to_string();
        let v: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        assert!(v["seconds"].as_f64().unwrap() >= 5.5, "{text}");
        assert_eq!(v["ended"], "time", "{text}");
        assert!(
            v["snapshot_gap_ms"]["p50"].as_f64().unwrap() > 0.0,
            "{text}"
        );
        assert!(v["input_to_ack_ms"]["p50"].as_f64().is_some(), "{text}");
        assert!(
            ["lan", "direct", "unknown"].contains(&v["path"].as_str().unwrap()),
            "{text}"
        );
        // Numbers and the path kind only: nothing of the link.
        let lower = text.to_ascii_lowercase();
        for hidden in [&link, &"ab".repeat(32), &"01".repeat(32)] {
            assert!(!lower.contains(&hidden.to_ascii_lowercase()), "{text}");
        }
        assert!(!lower.contains("stampede://"), "{text}");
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
