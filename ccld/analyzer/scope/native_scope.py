"""Optional native arithmetic for completed-step physical-scope scoring."""

from collections import namedtuple
import ctypes as ct
from functools import partial
from itertools import chain
from pathlib import Path
import struct
import sys
import weakref

from .fast_scope import FastScopeStream
from .first_hop import WINDOW, PhaseHistory, Sample


LIBRARY = "_scope_hotpath.so"
I64, SIZE = ct.c_int64, ct.c_size_t
KINDS = ("Collective", "S1", "ICG")
PackedRound = namedtuple("PackedRound", "op context times")


class Hit(ct.Structure):
    _fields_ = [("op", ct.c_uint64)] + [
        (key, I64) for key in ("anchor", "value", "limit", "key", "kind", "layout", "context",
                              "prior", "step_gap", "rank", "root", "peer_limit")
    ]


class Score(ct.Structure):
    _fields_ = [("baseline", I64), ("margin", I64), ("learned", SIZE), ("count", SIZE)]


def load_native(path=None):
    if sys.byteorder != "little":
        raise ValueError("native scorer requires a little-endian observer")
    library = ct.CDLL(str(path or Path(__file__).with_name(LIBRARY)))
    handle, integers = ct.c_void_p, ct.POINTER(I64)
    signatures = {
        "ccld_scope_abi": (ct.c_int, ()),
        "ccld_scope_create": (handle, (integers, SIZE, integers, SIZE)),
        "ccld_scope_destroy": (None, (handle,)),
        "ccld_scope_layout": (ct.c_int, (handle, integers, SIZE, I64, I64, ct.c_int)),
        "ccld_scope_prepare": (I64, (handle, I64, ct.c_char_p, SIZE)),
        "ccld_scope_score": (ct.c_int, (handle, SIZE, I64, ct.POINTER(Score), ct.POINTER(ct.POINTER(Hit)))),
        "ccld_scope_learn": (ct.c_int, (handle, SIZE, I64, integers, SIZE)),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(library, name)
        fn.restype, fn.argtypes = result, args
    if library.ccld_scope_abi() != 3:
        raise ValueError("unsupported native scope ABI")
    return library


def select_stream(backend, library=None):
    if backend == "python":
        return FastScopeStream
    if backend not in ("auto", "native"):
        raise ValueError("scope backend must be auto, python or native")
    try:
        library = load_native(library)
    except (OSError, AttributeError, ValueError) as error:
        if backend == "native":
            raise RuntimeError("requested native scope library is unavailable") from error
        return FastScopeStream
    return partial(NativeScopeStream, library=library)


def intern(catalog, value):
    return catalog.setdefault(value, len(catalog))


class Kernel:
    def __init__(self, stream, library):
        self.library = library
        self.ranks = tuple(stream.hosts)
        dense_ranks = {rank: index for index, rank in enumerate(self.ranks)}
        self.communicators = tuple(stream.layouts)
        self.members = []
        host_ids, coordinate_ids, skew_ids, membership_ids = {}, {}, {}, {}
        rank_config = []
        for rank, host in stream.hosts.items():
            ranks_coordinate = stream.coordinates.get(rank)
            rank_config.extend((
                intern(host_ids, host),
                intern(coordinate_ids, ranks_coordinate) if ranks_coordinate is not None else -1,
                intern(skew_ids, ranks_coordinate[0]) if ranks_coordinate is not None else -1,
            ))
        values = [value for threshold in stream.thresholds.values()
                  for value in (threshold.floor_ns, threshold.relative_percent, threshold.mad_multiplier,
                                threshold.relative_step_cap_ns)]
        policy_values = (I64 * len(values))(*values)
        rank_values = (I64 * len(rank_config))(*rank_config)
        self.handle = library.ccld_scope_create(rank_values, len(self.ranks), policy_values, len(stream.floors))
        if not self.handle:
            raise RuntimeError("could not allocate native scope state")
        weakref.finalize(self, library.ccld_scope_destroy, self.handle)
        for comm in self.communicators:
            ranks = stream.layouts[comm].ranks
            members = tuple(sorted(ranks))
            refs = (I64 * len(ranks))(*(dense_ranks[rank] for rank in ranks))
            if library.ccld_scope_layout(self.handle, refs, len(ranks), dense_ranks[members[0]],
                                         intern(membership_ids, members),
                                         len(stream.catalog[comm].hosts) == 1):
                raise RuntimeError("native scope rejected the communicator layout")
            self.members.append(members)
        self.contexts = []
        self.context_ids = {}

    def context(self, pair):
        pos = self.context_ids.get(pair)
        if pos is None:
            pos = self.context_ids[pair] = len(self.contexts)
            self.contexts.append(pair)
        return pos

    def prepare(self, step, data):
        count = self.library.ccld_scope_prepare(self.handle, step, data, len(data))
        if count < 0:
            raise ValueError("native scope rejected the packed step")
        return count

    def score(self, index, interval):
        state, hits = Score(), ct.POINTER(Hit)()
        if self.library.ccld_scope_score(self.handle, index, interval, ct.byref(state), ct.byref(hits)):
            raise ValueError("native scope could not score the completed step")
        return state, hits

    def learn(self, index, interval, excluded):
        args = (I64 * len(excluded))(*excluded) if excluded else None
        if self.library.ccld_scope_learn(self.handle, index, interval, args, len(excluded)):
            raise ValueError("native scope could not update its phase history")

    def sample(self, step, hit):
        rank = self.ranks[hit.rank]
        phase = self.contexts[hit.context][1]
        members = self.members[hit.layout]
        if hit.kind == 2:
            phase = self.contexts[hit.prior], self.contexts[hit.context], hit.step_gap
            members = (rank,)
        root = None if hit.root < 0 else self.ranks[hit.root]
        return Sample(KINDS[hit.kind], step, members, phase, hit.value,
                      self.communicators[hit.layout], hit.op, rank, hit.anchor, root)


class NativeBatch:
    def __init__(self, step, count):
        self.step = step
        self.count = count
        self.updates = []

    def __len__(self):
        return self.count


class NativeHistory:
    excursion = PhaseHistory.excursion

    def __init__(self, stream, index):
        self.kernel = stream.kernel
        self.index = index
        self.hosts = stream.hosts
        self.clock_offset = stream.clocks.offset
        self.corroborates = stream.incident

    def score(self, interval, batch):
        state, hits = self.kernel.score(self.index, interval)
        excursions = [self.excursion(self.kernel.sample(batch.step, hit), hit.limit, state.baseline, hit.peer_limit)
                      for hit in hits[:state.count]]
        rejected = bool(self.corroborates(excursions))
        learned = state.learned
        if not rejected:
            affected = {exc.sample.root for exc in excursions if exc.sample.kind == "ICG"}
            excluded = tuple(hits[index].key for index, exc in enumerate(excursions) if exc.sample.root in affected)
            batch.updates.append((self.index, interval, excluded))
            learned = min(learned + 1, WINDOW)
        return excursions, dict(margin_ns=state.margin, baseline_step_ns=state.baseline, rejected=rejected,
                                baseline_samples=learned, provisional=learned < WINDOW)


class NativeScopeStream(FastScopeStream):
    backend = "native"

    def __init__(self, *args, library, **kwargs):
        super().__init__(*args, **kwargs)
        self.library = library

    def make_histories(self):
        self.kernel = Kernel(self, self.library)
        self.packers = {comm: (index, len(self.layouts[comm].ranks),
                               struct.Struct(f"<{3 + 2 * len(self.layouts[comm].ranks)}Q").pack)
                        for index, comm in enumerate(self.kernel.communicators)}
        return {floor: NativeHistory(self, index) for index, floor in enumerate(self.floors)}

    def make_round(self, comm, op, step, domain, phase, ranks, times):
        return PackedRound(op, self.kernel.context((domain, phase)), times)

    def step_anchors(self, buffer):
        return {(comm, rank): start
                for comm, group in buffer.items() if comm in self.anchor_comms
                for rank, (start, _) in enumerate(group[0].times)}

    def prepare_step(self, buffer, step):
        pieces = []
        for comm, group in buffer.items():
            index, world, pack = self.packers[comm]
            rows = group.values()
            if world == 2:
                pieces.extend([pack(index, context, op, start0, end0, start1, end1)
                               for op, context, ((start0, end0), (start1, end1)) in rows])
            elif world == 4:
                pieces.extend([pack(index, context, op, start0, end0, start1, end1, start2, end2, start3, end3)
                               for op, context, ((start0, end0), (start1, end1),
                                                  (start2, end2), (start3, end3)) in rows])
            else:
                pieces.extend(pack(index, row.context, row.op, *chain.from_iterable(row.times))
                              for row in rows)
        return NativeBatch(step, self.kernel.prepare(step, b"".join(pieces)))

    def score(self, step, interval, batch):
        super().score(step, interval, batch)
        # Score both policies before advancing either window. Reuse statistics
        # only if the two policies have retained identical history samples.
        for update in batch.updates:
            self.kernel.learn(*update)
