"""Independent first-bucket waits must survive late pipeline admission."""

from types import SimpleNamespace
from ccld.analyzer.dense_runtime.chain import Chain


def fixture():
    graph = Chain()
    m = SimpleNamespace(
        members={"dp": {0: 0, 1: 1}, "p0": {0: 0, 1: 2}, "p1": {0: 1, 1: 3}},
        hosts={("dp", r): str(r) for r in range(2)},
        invalid=set(),
        limit=16,
        rounds={},
        done={"dp": 2},
        startup_ns=200,
        hang=100,
        watermarks={"0": 2000, "1": 2000},
    )
    for g in (0, 1):
        graph.layout[g] = dict(pp=[g, g + 2], dp=[0, 1], nb=1, first=16, tie=0)

    def receive(g, n, width=32):
        row = dict(
            comm_hash="p" + str(g),
            op_count=n + 2**63,
            native_p2p=True,
            rank=0,
            peer=1,
            peer_ordinal=n,
            op="Recv",
            count=width,
        )
        for tag in ("entered", "complete"):
            e = dict(row, event=tag, mono_ns=n * 10 + (tag == "complete"))
            graph.pipeline.observe(graph, m, e)
            graph.observe(e)

    def entry(g, n):
        e = dict(
            event="entered",
            comm_hash="dp",
            op_count=n,
            op="AllReduce",
            rank=g,
            count=16,
            mono_ns=n * 20 + 5,
        )
        graph.pipeline.observe(graph, m, e)
        x = m.rounds.setdefault(
            ("dp", n),
            SimpleNamespace(entered={}, closed=False, bad=False, posted=set()),
        )
        x.entered[g] = e

    for g in (0, 1):
        for n in range(1, 5):
            receive(g, n)
            if n % 2 == 0:
                entry(g, n // 2)
    receive(1, 5)
    receive(1, 6)
    entry(1, 3)
    row = dict(
        event="source",
        comm_hash="dp",
        op_count=3,
        kind="H1",
        stage="prefix",
        roots=[0],
        admission=[0],
        device=[],
        observed_ns=1000,
    )
    m.rounds["dp", 3].posted.add("H1")
    return graph, m, row, receive, entry


def test_real_absence_starts_after_required_receive_and_delivery():
    graph, m, row, recv, enter = fixture()
    assert graph.pipeline.hold(graph, m, row, 1000)
    out = []
    recv(0, 5)
    graph.tick(m, 1100, out.append)
    recv(0, 6)
    graph.tick(m, 1240, out.append)
    m.watermarks["1"] = 1250
    graph.tick(m, 1500, out.append)
    assert not out
    m.watermarks["1"] = 1500
    graph.tick(m, 1500, out.append)
    graph.tick(m, 1600, out.append)
    assert len(out) == 1 and out[0]["stage"] == "after_pipeline_input"
    assert out[0]["roots"] == [0] and out[0]["kind"] == "H1"


def test_admitted_rank_may_still_have_independent_device_stall():
    graph, m, row, recv, enter = fixture()
    assert graph.pipeline.hold(graph, m, row, 1000)
    out = []
    recv(0, 5)
    recv(0, 6)
    enter(0, 3)
    graph.tick(m, 1050, out.append)
    assert not out and not m.rounds["dp", 3].posted
    assert not graph.summary()["pending"]
    assert graph.stats["pipeline_arrived"] == 1


def test_stalled_or_lost_pipeline_is_not_silently_hidden():
    for reason in ("pipeline_progress_missing", "pipeline_coverage_gap"):
        graph, m, row, recv, enter = fixture()
        assert graph.pipeline.hold(graph, m, row, 1000)
        if reason == "pipeline_coverage_gap":
            m.invalid.add("p0")
        out = []
        graph.tick(m, 1250, out.append)
        assert len(out) == 1 and out[0]["event"] == "unresolved"
        assert out[0]["reason"] == reason and out[0]["roots"] == [0]
        assert not graph.summary()["pending"]


def test_indeterminate_schedule_cannot_veto_h1():
    for condition in (
        "width",
        "ordinals",
        "capacity",
        "wrong_peer",
        "already_ready",
        "invalid",
    ):
        graph, m, row, recv, enter = fixture()
        if condition == "width":
            recv(0, 5, 128)
        if condition == "ordinals":
            recv(0, 7)
        if condition == "capacity":
            m.limit = 0
        if condition == "wrong_peer":
            graph.layout[1]["nb"] = 2
        if condition == "already_ready":
            recv(0, 5)
            recv(0, 6)
        if condition == "invalid":
            m.invalid.add("p0")
        assert not graph.pipeline.hold(graph, m, row, 1000)


def test_one_local_checkpoint_needs_corroboration():
    for mode in ("agreement", "conflict", "missing", "late_registration"):
        graph, m, row, recv, enter = fixture()
        graph.pipeline.entries[0].popleft()
        if mode == "conflict":
            graph.pipeline.entries[1][0] = ("dp", 2, 3, 42)
        if mode == "missing":
            graph.pipeline.entries[1].popleft()
        if mode == "late_registration":
            m.members["dp"].pop(1)
        assert graph.pipeline.hold(graph, m, row, 1000) == (mode == "agreement")


def test_first_entry_is_remembered_while_members_register():
    graph, m, row, recv, enter = fixture()
    m.worlds = {"dp": 2}
    m.members["dp"].pop(1)
    graph.pipeline.entries.clear()
    graph.pipeline.receive[0] = ("p0", 1, 32, 2, 15)
    enter(0, 1)
    assert graph.pipeline.entries[0][-1][:3] == ("dp", 1, 2)
    m.worlds["dp"] = 4
    graph.pipeline.entries.clear()
    enter(0, 1)
    assert not graph.pipeline.entries
