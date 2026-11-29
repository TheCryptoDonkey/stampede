//! What a client's link and the host's server loop did, in numbers.
//!
//! [`NetCollector`] is fed three things by the caller and does no I/O:
//! snapshot arrivals and input sends (the session's two hooks, see
//! [`ClientSession::record_net`](crate::ClientSession::record_net)) and the link
//! statistics read about once a second. [`NetCollector::summary`] turns them
//! into a [`NetSummary`]. Time is the caller's local millisecond clock, the one
//! the session is updated with, so a virtual clock makes a scripted run exact.
//!
//! It only listens. It never changes what the session sends, predicts or draws.
//!
//! **What `input_to_ack_ms` is.** It is the time from an input's first send to the first
//! snapshot whose `ack_seq` covers it. `ack_seq` is the host's applied input number, which
//! advances on a tick whose input never arrived (the host repeats the last one) as well as on
//! one that did. So the figure is mostly the client's own lead (half the round trip and two
//! ticks) plus the host's tick schedule, the wait for the next snapshot and the trip down. It
//! does not see an input that is late or lost on the way up: that input is acknowledged as
//! promptly as one that arrived. The host's starved-tick count (`HostStats::starved_ticks`) is
//! the figure for the way up. A host stall does show in it, and an input sent after the host
//! has already passed its number is acknowledged by the next snapshot, a near-zero sample.
//!
//! Percentiles are nearest-rank: the value at position `ceil(p/100 * n)` of the
//! sorted samples.

use std::collections::{BTreeSet, VecDeque};

use crate::proto::SNAPSHOT_EVERY_TICKS;
use crate::transport::LinkStats;

/// The gap between snapshots the host aims for, in milliseconds: one every
/// [`SNAPSHOT_EVERY_TICKS`] ticks of a 60 Hz simulation.
pub const EXPECTED_GAP_MS: f64 = 1000.0 * SNAPSHOT_EVERY_TICKS as f64 / 60.0;

const EVERY: u32 = SNAPSHOT_EVERY_TICKS as u32;

/// Samples kept per series. A run past this keeps what it has (a 3,600 s run at
/// 60 inputs a second is 216,000).
const MAX_SAMPLES: usize = 400_000;
/// Missing snapshots whose tick numbers are listed.
const MAX_LISTED_MISSING: usize = 64;
/// Inputs waiting for a snapshot to acknowledge them. Snapshots that stop
/// coming leave these behind; the oldest go first.
const MAX_PENDING: usize = 4096;

/// Percentiles of a series, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub samples: usize,
}

/// Snapshots that never arrived, found by tick number.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Missing {
    /// Snapshots the host's cadence implies, from the first to the last that
    /// arrived in each race.
    pub expected: u64,
    pub count: u64,
    /// The first few, as the tick numbers they would have carried.
    pub ticks: Vec<u32>,
}

impl Missing {
    pub fn percent(&self) -> f64 {
        if self.expected == 0 {
            0.0
        } else {
            100.0 * self.count as f64 / self.expected as f64
        }
    }
}

/// Everything a run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NetSummary {
    /// Round trip from the link statistics, sampled about once a second.
    pub rtt_ms: Option<Spread>,
    /// The last link statistics read while the link was up.
    pub link: Option<LinkStats>,
    /// Arrival gap between consecutive snapshots of a race.
    pub snapshot_gap_ms: Option<Spread>,
    /// How far each gap was from [`EXPECTED_GAP_MS`], either way.
    pub snapshot_jitter_ms: Option<Spread>,
    pub snapshots: u64,
    /// Snapshots that arrived behind a newer one.
    pub snapshots_reordered: u64,
    pub snapshots_missing: Missing,
    /// From sending an input to the first snapshot that acknowledges it. The host
    /// acknowledges a starved tick too, so this does not see late or lost inputs
    /// on the way up (see the module docs).
    pub input_to_ack_ms: Option<Spread>,
    pub inputs_sent: u64,
    pub inputs_acked: u64,
    /// Races the snapshots came from.
    pub races: u32,
}

/// Collects the numbers. See the module docs.
#[derive(Clone, Debug, Default)]
pub struct NetCollector {
    rtt: Vec<f64>,
    link: Option<LinkStats>,

    race: Option<u8>,
    races: u32,
    last_arrival: Option<u64>,
    newest_tick: Option<u32>,
    /// `tick / EVERY` of each snapshot of this race.
    buckets: BTreeSet<u32>,
    gaps: Vec<f64>,
    jitter: Vec<f64>,
    snapshots: u64,
    reordered: u64,
    missing: Missing,

    input_race: Option<u8>,
    highest_sent: Option<u32>,
    pending: VecDeque<(u32, u64)>,
    acks: Vec<f64>,
    inputs_sent: u64,
}

impl NetCollector {
    pub fn new() -> Self {
        Self::default()
    }

    /// A snapshot of `race` carrying `tick` and `ack_seq` arrived at `now_ms`.
    pub fn on_snapshot(&mut self, race: u8, tick: u32, ack_seq: u32, now_ms: u64) {
        if self.race != Some(race) {
            self.close_race();
            self.race = Some(race);
            self.races += 1;
        }
        self.snapshots += 1;
        match self.newest_tick {
            Some(newest) if tick <= newest => self.reordered += 1,
            _ => self.newest_tick = Some(tick),
        }
        self.buckets.insert(tick / EVERY);
        if let Some(last) = self.last_arrival {
            let gap = now_ms.saturating_sub(last) as f64;
            if self.gaps.len() < MAX_SAMPLES {
                self.gaps.push(gap);
                self.jitter.push((gap - EXPECTED_GAP_MS).abs());
            }
        }
        self.last_arrival = Some(now_ms);
        // Acknowledgements belong to the race the inputs were sent in.
        while self.input_race == Some(race)
            && self.pending.front().is_some_and(|(seq, _)| *seq <= ack_seq)
        {
            let (_, sent) = self.pending.pop_front().unwrap();
            if self.acks.len() < MAX_SAMPLES {
                self.acks.push(now_ms.saturating_sub(sent) as f64);
            }
        }
    }

    /// A lossy packet of `race` went out at `now_ms`, carrying the `count`
    /// consecutive inputs that end at `seq`. Only inputs not sent before are
    /// timed: the older ones in the packet are repeats.
    pub fn on_inputs_sent(&mut self, race: u8, seq: u32, count: usize, now_ms: u64) {
        if self.input_race != Some(race) {
            self.input_race = Some(race);
            self.highest_sent = None;
            self.pending.clear();
        }
        let first = (seq + 1).saturating_sub(count as u32);
        for n in first..=seq {
            if self.highest_sent.is_some_and(|h| n <= h) {
                continue;
            }
            self.highest_sent = Some(n);
            self.inputs_sent += 1;
            if self.pending.len() == MAX_PENDING {
                self.pending.pop_front();
            }
            self.pending.push_back((n, now_ms));
        }
    }

    /// The link statistics as the transport has them now; `None` when it has
    /// none (the link is down, or the transport keeps none). Call about once a
    /// second.
    pub fn on_link(&mut self, stats: Option<LinkStats>) {
        if let Some(stats) = stats {
            if self.rtt.len() < MAX_SAMPLES {
                self.rtt.push(stats.rtt_us as f64 / 1000.0);
            }
            self.link = Some(stats);
        }
    }

    /// The summary so far. Does not stop collecting.
    pub fn summary(&self) -> NetSummary {
        let mut open = self.clone();
        open.close_race();
        NetSummary {
            rtt_ms: spread(&open.rtt),
            link: open.link,
            snapshot_gap_ms: spread(&open.gaps),
            snapshot_jitter_ms: spread(&open.jitter),
            snapshots: open.snapshots,
            snapshots_reordered: open.reordered,
            snapshots_missing: open.missing,
            input_to_ack_ms: spread(&open.acks),
            inputs_sent: open.inputs_sent,
            inputs_acked: open.acks.len() as u64,
            races: open.races,
        }
    }

    /// Count the race's missing snapshots, then forget its running state: the
    /// next race's gaps and ticks are not continuous with it.
    fn close_race(&mut self) {
        if let (Some(&low), Some(&high)) = (self.buckets.first(), self.buckets.last()) {
            self.missing.expected += (high - low) as u64 + 1;
            for bucket in low..=high {
                if !self.buckets.contains(&bucket) {
                    self.missing.count += 1;
                    if self.missing.ticks.len() < MAX_LISTED_MISSING {
                        self.missing.ticks.push(bucket * EVERY);
                    }
                }
            }
        }
        self.buckets.clear();
        self.last_arrival = None;
        self.newest_tick = None;
    }
}

fn spread(samples: &[f64]) -> Option<Spread> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |p: f64| {
        let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
        sorted[rank.clamp(1, sorted.len()) - 1]
    };
    Some(Spread {
        p50: at(50.0),
        p95: at(95.0),
        p99: at(99.0),
        max: *sorted.last().unwrap(),
        samples: sorted.len(),
    })
}

#[cfg(feature = "native")]
impl NetSummary {
    /// The report as JSON. It carries numbers only: no persona, address, room
    /// code or invite. `seconds` is how long the run lasted, `path` how the
    /// link reached the host (`"lan"`, `"direct"`, ...), `client` the session's
    /// own counters.
    pub fn to_json(
        &self,
        seconds: f64,
        path: &str,
        client: serde_json::Value,
    ) -> serde_json::Value {
        use serde_json::{json, Value};
        let round = |v: f64| (v * 100.0).round() / 100.0;
        let spread = |s: &Option<Spread>, with_max: bool| -> Value {
            match s {
                None => Value::Null,
                Some(s) => {
                    let mut v = json!({"p50": round(s.p50), "p95": round(s.p95), "p99": round(s.p99), "samples": s.samples});
                    if with_max {
                        v["max"] = round(s.max).into();
                    }
                    v
                }
            }
        };
        let link = self.link.unwrap_or_default();
        let rtt = match &self.rtt_ms {
            None => Value::Null,
            Some(s) => json!({"p50": round(s.p50), "p95": round(s.p95), "samples": s.samples}),
        };
        json!({
            "event": "net_report",
            "seconds": round(seconds),
            "path": path,
            "races": self.races,
            "rtt_ms": rtt,
            "sent_packets": link.sent_packets,
            "lost_packets": link.lost_packets,
            "lossy": {
                "sent": link.lossy_sent,
                "received": link.lossy_received,
                "send_overflows": link.lossy_send_overflows,
                "send_refused": link.lossy_send_refused,
                "inbound_dropped": link.lossy_inbound_dropped,
                "send_queue_bytes": link.lossy_send_queue_bytes,
            },
            "link": {
                "mtu": link.mtu,
                "max_lossy_len": link.max_lossy_len,
                "cwnd_bytes": link.cwnd_bytes,
                "congestion_events": link.congestion_events,
                "bytes_sent": link.bytes_sent,
                "bytes_received": link.bytes_received,
            },
            "snapshots": self.snapshots,
            "snapshots_reordered": self.snapshots_reordered,
            "snapshot_gap_ms": spread(&self.snapshot_gap_ms, true),
            "snapshot_expected_gap_ms": round(EXPECTED_GAP_MS),
            "snapshot_jitter_ms": match &self.snapshot_jitter_ms {
                None => Value::Null,
                Some(s) => json!({"p95": round(s.p95), "p99": round(s.p99)}),
            },
            "snapshots_missing": {
                "count": self.snapshots_missing.count,
                "expected": self.snapshots_missing.expected,
                "percent": round(self.snapshots_missing.percent()),
                "ticks": self.snapshots_missing.ticks,
            },
            "inputs_sent": self.inputs_sent,
            "inputs_acked": self.inputs_acked,
            "input_to_ack_ms": spread(&self.input_to_ack_ms, false),
            "client": client,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scripted_series_gives_the_expected_percentiles_and_missing_count() {
        let mut c = NetCollector::new();
        // Snapshots for ticks 0, 2 ... 198 (100 of them) except 10 and 22,
        // which never arrive. They come every 33 ms, so the arrival after each
        // lost one is 66 ms on; two more arrive 33 ms late, and one 50 ms late.
        let mut now = 1000u64;
        let mut sent = 0;
        for tick in (0..200u32).step_by(2) {
            now += 33;
            if tick == 10 || tick == 22 {
                continue;
            }
            now += match sent {
                40 | 60 => 33,
                80 => 50,
                _ => 0,
            };
            sent += 1;
            c.on_snapshot(1, tick, 0, now);
        }
        let s = c.summary();
        assert_eq!(s.snapshots, 98);
        assert_eq!(s.snapshots_missing.count, 2);
        assert_eq!(s.snapshots_missing.expected, 100);
        assert_eq!(s.snapshots_missing.ticks, vec![10, 22]);
        assert!((s.snapshots_missing.percent() - 2.0).abs() < 1e-9);
        // 97 gaps: ninety-two of 33, four of 66, one of 83.
        let gap = s.snapshot_gap_ms.unwrap();
        assert_eq!(gap.samples, 97);
        assert_eq!(
            (gap.p50, gap.p95, gap.p99, gap.max),
            (33.0, 66.0, 83.0, 83.0)
        );
        // Jitter is the distance from 33.33 ms.
        let jitter = s.snapshot_jitter_ms.unwrap();
        assert!((jitter.p95 - (66.0 - EXPECTED_GAP_MS)).abs() < 1e-9);
        assert!((jitter.p99 - (83.0 - EXPECTED_GAP_MS)).abs() < 1e-9);
    }

    #[test]
    fn inputs_are_timed_from_first_send_to_the_first_acknowledging_snapshot() {
        let mut c = NetCollector::new();
        // Inputs 1..=6, one per packet at 0, 16, 32 ... ms; each packet repeats
        // the four before it, which must not restart their clocks.
        for n in 1..=6u32 {
            c.on_inputs_sent(1, n, n.min(5) as usize, (n as u64 - 1) * 16);
        }
        assert_eq!(c.summary().inputs_sent, 6);
        // A snapshot at 60 ms acknowledges 1..=3 (sent at 0, 16, 32).
        c.on_snapshot(1, 4, 3, 60);
        // A late snapshot at 100 ms with an older ack changes nothing; one at
        // 110 ms acknowledges 4..=6 (sent at 48, 64, 80).
        c.on_snapshot(1, 2, 2, 100);
        c.on_snapshot(1, 6, 6, 110);
        let s = c.summary();
        assert_eq!(s.inputs_acked, 6);
        let ack = s.input_to_ack_ms.unwrap();
        // Sorted: 28, 44, 60, 30, 46, 62 -> 28 30 44 46 60 62.
        assert_eq!(
            (ack.p50, ack.p95, ack.p99, ack.max),
            (44.0, 62.0, 62.0, 62.0)
        );
        assert_eq!(s.snapshots_reordered, 1);
    }

    #[test]
    fn a_new_race_starts_its_gaps_ticks_and_inputs_afresh() {
        let mut c = NetCollector::new();
        c.on_inputs_sent(1, 1, 1, 0);
        c.on_snapshot(1, 0, 0, 100);
        c.on_snapshot(1, 2, 0, 133);
        // The next race, a long wait later: no 5 s gap, and its tick 0 is not
        // "before" the old race's tick 2.
        c.on_snapshot(2, 0, 0, 5133);
        c.on_inputs_sent(2, 1, 1, 5150);
        c.on_snapshot(2, 4, 1, 5200); // tick 2 missing
        let s = c.summary();
        assert_eq!(s.races, 2);
        assert_eq!(s.snapshot_gap_ms.unwrap().max, 67.0);
        assert_eq!(s.snapshots_reordered, 0);
        assert_eq!(
            (s.snapshots_missing.count, s.snapshots_missing.expected),
            (1, 5)
        );
        assert_eq!(s.snapshots_missing.ticks, vec![2]);
        // Input 1 of the first race was never acknowledged; it is not carried
        // into the second race's acknowledgements (50 ms from 5150 to 5200).
        assert_eq!(s.inputs_sent, 2);
        assert_eq!(s.inputs_acked, 1);
        assert_eq!(s.input_to_ack_ms.unwrap().max, 50.0);
    }

    #[test]
    fn link_statistics_are_sampled_and_the_last_kept() {
        let mut c = NetCollector::new();
        assert!(c.summary().rtt_ms.is_none());
        for (i, us) in [2000u32, 4000, 3000, 9000].into_iter().enumerate() {
            let stats = LinkStats {
                rtt_us: us,
                lost_packets: i as u64,
                ..LinkStats::default()
            };
            c.on_link(Some(stats));
        }
        c.on_link(None); // the link closed: the last reading stays
        let s = c.summary();
        let rtt = s.rtt_ms.unwrap();
        assert_eq!((rtt.p50, rtt.p95, rtt.samples), (3.0, 9.0, 4));
        assert_eq!(s.link.unwrap().lost_packets, 3);
    }

    #[cfg(feature = "native")]
    #[test]
    fn the_json_names_nothing_about_who_or_where() {
        let mut c = NetCollector::new();
        c.on_snapshot(1, 0, 0, 10);
        let text = c
            .summary()
            .to_json(1.0, "lan", serde_json::json!({}))
            .to_string();
        assert!(text.contains("\"event\":\"net_report\"") && text.contains("snapshots_missing"));
        for forbidden in ["persona", "addr", "token", "code", "invite", "npub"] {
            assert!(!text.contains(forbidden), "{forbidden}");
        }
    }
}
