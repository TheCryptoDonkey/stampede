//! `stampede-headless net-report` against a real host on localhost QUIC.
//!
//! The host runs in this process (a dedicated room with three bots); the report
//! comes from the real binary as a separate process, joining by address and
//! token as a tool on another machine would.

use std::io::Read;
use std::net::{Ipv4Addr, UdpSocket};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use decented_net::Identity;
use race_session::{
    HostAuthority, HostConfig, HostNetEvent, HostPhase, HostTransport, PeerKey, QuicHost,
};

const REPORT_SECONDS: u64 = 10;

/// A runtime identity with a persona's approval, as the host needs to show.
fn approved() -> Identity {
    let persona = nostr::Keys::generate();
    let runtime = Identity::ephemeral();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let event = decented_signet::attestation::unsigned_attestation(
        race_session::APP_TAG,
        &persona.public_key(),
        &nostr::PublicKey::from_byte_array(runtime.pubkey().to_bytes()),
        now,
    )
    .sign_with_keys(&persona)
    .unwrap();
    runtime.with_attestation(serde_json::to_string(&event).unwrap())
}

/// The listener, shared so its address and token can be read once it is up.
struct Shared(Arc<Mutex<QuicHost>>);

impl HostTransport for Shared {
    fn poll(&mut self) -> Option<HostNetEvent> {
        self.0.lock().unwrap().poll()
    }
    fn send_reliable(&mut self, peer: PeerKey, bytes: Vec<u8>) {
        self.0.lock().unwrap().send_reliable(peer, bytes);
    }
    fn send_lossy(&mut self, peer: PeerKey, bytes: Vec<u8>) {
        self.0.lock().unwrap().send_lossy(peer, bytes);
    }
    fn kick(&mut self, peer: PeerKey) {
        self.0.lock().unwrap().kick(peer);
    }
    fn disconnect(&mut self, peer: PeerKey) {
        self.0.lock().unwrap().disconnect(peer);
    }
    fn confirm_timeout(&mut self, peer: PeerKey) {
        self.0.lock().unwrap().confirm_timeout(peer);
    }
    fn set_open(&mut self, open: bool) {
        self.0.lock().unwrap().set_open(open);
    }
    fn set_open_keeping_token(&mut self, open: bool) {
        self.0.lock().unwrap().set_open_keeping_token(open);
    }
    fn rtt_ms(&self, peer: PeerKey) -> Option<u32> {
        self.0.lock().unwrap().rtt_ms(peer)
    }
    fn shutdown(&mut self) {
        self.0.lock().unwrap().shutdown();
    }
}

/// A dedicated room on localhost: its loop sleeps 4 ms a pass, as the headless
/// host's does, and starts a race once every human is ready.
fn spawn_host(stop: Arc<AtomicBool>) -> (std::thread::JoinHandle<()>, String, String) {
    let free_port = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let (told, hear) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let mut net = race_session::net_config(std::env::temp_dir()).lan_only();
        net.lan_port = free_port;
        net.host_has_player = false;
        let link = Arc::new(Mutex::new(race_session::host_room(
            &net,
            &approved(),
            "Net report test",
        )));
        let config = HostConfig {
            bots: 3,
            laps: 1,
            seed: 7,
            auto_start: false,
            ..HostConfig::default()
        };
        let mut host = HostAuthority::new_headless(Box::new(Shared(link.clone())), config);
        let start = Instant::now();
        let mut told = Some(told);
        while !stop.load(Ordering::Relaxed) {
            let now = start.elapsed().as_millis() as u64;
            host.update(now);
            if let Some(tx) = told.take_if(|_| link.lock().unwrap().is_ready()) {
                let guard = link.lock().unwrap();
                let handle = guard.handle().unwrap();
                let port = handle.local_addr().unwrap().port();
                tx.send((format!("127.0.0.1:{port}"), handle.lan_token()))
                    .unwrap();
            }
            let ready: Vec<bool> = host
                .lobby_view()
                .seats
                .iter()
                .filter(|s| !s.bot)
                .map(|s| s.ready)
                .collect();
            if host.phase() == HostPhase::Lobby && !ready.is_empty() && ready.iter().all(|r| *r) {
                host.start_race(now);
            }
            std::thread::sleep(Duration::from_millis(4));
        }
        host.shutdown();
    });
    let (addr, token) = hear
        .recv_timeout(Duration::from_secs(10))
        .expect("the host listened");
    (thread, addr, token)
}

fn report_against(addr: &str, token: &str, seconds: u64) -> (String, String, bool) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_stampede-headless"))
        .args([
            "net-report",
            "--test-identity",
            "--addr",
            addr,
            "--token",
            token,
            "--seconds",
            &seconds.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut out, mut err) = (String::new(), String::new());
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut out)
        .unwrap();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    let ok = child.wait().unwrap().success();
    (out, err, ok)
}

/// Run once; a timing check that misses is run once more, and both are shown.
#[test]
fn net_report_on_localhost_shows_a_healthy_link_and_loop() {
    let mut failures = Vec::new();
    for attempt in 1..=2 {
        let stop = Arc::new(AtomicBool::new(false));
        let (host, addr, token) = spawn_host(stop.clone());
        let (out, err, ok) = report_against(&addr, &token, REPORT_SECONDS);
        stop.store(true, Ordering::Relaxed);
        host.join().unwrap();
        match check(&out, &err, ok, &addr, &token) {
            Ok(line) => {
                println!("net report (attempt {attempt}): {line}");
                return;
            }
            Err(why) => {
                eprintln!("net report attempt {attempt} failed: {why}\n{out}");
                failures.push(why);
            }
        }
    }
    panic!("both attempts failed: {failures:?}");
}

fn check(out: &str, err: &str, ok: bool, addr: &str, token: &str) -> Result<String, String> {
    if !ok {
        return Err(format!("the tool failed: {err}"));
    }
    // One line, valid JSON, and nothing about where or who.
    if out.lines().count() != 1 {
        return Err(format!("stdout is not one line: {out:?}"));
    }
    if out.contains(token) || out.contains(addr) || out.contains("127.0.0.1") {
        return Err("the line names the address or token".into());
    }
    let v: serde_json::Value =
        serde_json::from_str(out.trim()).map_err(|e| format!("not JSON: {e}"))?;
    let seated = v["time_to_seated_ms"].as_u64().ok_or("missing time to seated")?;
    let first_snapshot = v["first_snapshot_ms"].as_u64().ok_or("missing time to first race snapshot")?;
    if seated > first_snapshot {
        return Err(format!("first race snapshot at {first_snapshot} ms precedes seating at {seated} ms"));
    }
    let num = |path: &[&str]| -> Result<f64, String> {
        let mut at = &v;
        for key in path {
            at = &at[*key];
        }
        at.as_f64()
            .ok_or_else(|| format!("no number at {path:?} in {out}"))
    };
    let gap = num(&["snapshot_gap_ms", "p50"])?;
    let missing = num(&["snapshots_missing", "percent"])?;
    let ack = num(&["input_to_ack_ms", "p50"])?;
    let rtt = num(&["rtt_ms", "p50"])?;
    let ran = num(&["seconds"])?;
    if !(REPORT_SECONDS as f64 - 1.0..=REPORT_SECONDS as f64 + 2.0).contains(&ran) {
        return Err(format!("ran {ran} s"));
    }
    if v["path"] != "lan" {
        return Err(format!("path {}", v["path"]));
    }
    if !(30.0..=37.0).contains(&gap) {
        return Err(format!("snapshot_gap_ms.p50 {gap}"));
    }
    if missing >= 1.0 {
        return Err(format!("snapshots missing {missing}%"));
    }
    if !(15.0..=120.0).contains(&ack) {
        return Err(format!("input_to_ack_ms.p50 {ack}"));
    }
    if rtt >= 10.0 {
        return Err(format!("rtt_ms.p50 {rtt}"));
    }
    Ok(out.trim().to_string())
}

#[path = "net_report/queue.rs"]
mod queue;
