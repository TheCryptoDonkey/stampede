//! Recording for the net report only listens: a client with it on and one with
//! it off, in identical rooms, play identically.

use super::*;

/// One room with one client over a lossy 80 ms link, run for the same virtual
/// time; `record` turns the recorder on.
fn played(record: bool) -> Net {
    let mut net = Net::new(Net::cfg(3, 1));
    let a = net.join("Ann", 0, link(80, 0.05), Pilot::Weave);
    if record {
        net.clients[a].s.record_net();
    }
    assert!(net.run_until(5, 3000, |n| *n.clients[a].s.phase() == ClientPhase::Lobby));
    net.clients[a].s.set_ready(true);
    assert!(net.run_until(5, 3000, |n| n.host.phase() == HostPhase::Racing));
    net.run_for(4, crate::host::START_LEAD_MS + 8000);
    net
}

#[test]
fn recording_the_net_report_changes_nothing_about_play() {
    let mut on = played(true);
    let off = played(false);
    let (a, b) = (&on.clients[0].s, &off.clients[0].s);
    assert!(a.stats().snapshots > 100, "the race ran");
    assert_eq!(format!("{:?}", a.stats()), format!("{:?}", b.stats()));
    assert_eq!(a.last_ack(), b.last_ack());
    assert_eq!(a.next_input(), b.next_input());
    let (va, vb) = (a.view().unwrap(), b.view().unwrap());
    for (x, y) in va.world.racers.iter().zip(&vb.world.racers) {
        assert_eq!(x.pos, y.pos);
    }
    assert_eq!(va.correction, vb.correction);
    // And it did record: every snapshot, and the inputs the snapshots acknowledged.
    let snapshots = on.clients[0].s.stats().snapshots;
    let summary = on.clients[0].s.net_collector().unwrap().summary();
    assert_eq!(summary.snapshots, snapshots);
    assert!(summary.inputs_acked > 100 && summary.input_to_ack_ms.is_some());
    // The loopback keeps no link statistics.
    assert!(on.clients[0].s.link_stats().is_none());
}
