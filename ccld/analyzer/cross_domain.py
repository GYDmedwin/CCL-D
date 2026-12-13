"""Raise cross-domain H1 explanations backed by observed wait scopes."""
from collections import defaultdict
from .wait_history import TRANSPARENT


def trace_frontier(operation, predecessors):
    """Return all reachable leaves and an explicit cycle flag, including mixed exits."""
    frontier, visiting, done = set(), set(), set()
    stack = [(operation, False)]
    cyclic = False
    while stack:
        node, exiting = stack.pop()
        if exiting:
            visiting.remove(node)
            done.add(node)
        elif node in visiting:
            cyclic = True
        elif node not in done:
            visiting.add(node)
            stack.append((node, True))
            if predecessors.get(node):
                stack.extend((p, False) for p in predecessors[node])
            elif node != operation:
                frontier.add(node)
    return sorted(frontier), cyclic


def upstream_frontier(operation, predecessors):
    leaves, cycle = trace_frontier(operation, predecessors)
    return [] if cycle else leaves


def covered(comm):
    return comm and not comm.gap and not comm.ended and len(comm.observed) == comm.world


def missing_at(comm, op, rank):
    if not covered(comm) or comm.next_op != op or not comm.last_hang:
        return False
    alert_op, kind, missing = comm.last_hang
    return (alert_op == op and kind == 'H1' and rank in missing
            and comm.observed.get(rank, op) < op and rank not in comm.pending.get(op, {}))


def waiting_at(comm, op, rank):
    return bool(covered(comm) and comm.pending.get(op, {}).get(rank, {}).get('event')
                in ('entered', 'snapshot'))


class CrossDomainWaits:
    def __init__(self, capacity=131072):
        self.capacity = capacity
        self.active = {}
        self.reported = {}

    def add(self, event):
        if event.get('wait_source') in TRANSPARENT:
            # The consumer has already been bound by the capture layer.
            # Its missing entry on this cut reflects delivery order.
            return
        key = (event['comm_hash'], event['op_count'], event['rank'], event['wait_id'])
        if event['active']:
            target = (event['producer_comm'], event['producer_op'], event['producer_rank'])
            if key in self.active and self.active[key] != target:
                raise ValueError('conflicting producer identity for active wait')
            if key not in self.active and len(self.active) >= self.capacity:
                raise ValueError('collective wait capacity exceeded')
            self.active[key] = target
        else:
            if 'producer_comm' in event:
                target = (event['producer_comm'], event['producer_op'], event['producer_rank'])
                if self.active.get(key) != target:
                    return
            self.active.pop(key, None)

    def evaluate(self, comms, emit, pipeline=None):
        if not self.active and not self.reported:
            return
        links, missing = defaultdict(set), {}
        for (comm, op, rank, _), (upstream, up_op, up_rank) in self.active.items():
            current = comms.get(comm)
            if not missing_at(current, op, rank) or not waiting_at(comms.get(upstream), up_op, up_rank):
                continue
            if pipeline is not None and not pipeline.same_rank(comm, rank, upstream, up_rank):
                continue
            links[comm, op].add((rank, upstream, up_op, up_rank))
            missing[comm, op] = current.last_hang[2]
        self.resolve(links, missing, emit, pipeline)

    def resolve(self, links, missing_by_op, emit, pipeline):
        """Input edges have already passed both endpoint checks in the same cut."""
        predecessors = {key: {(c, n) for _, c, n, _ in edges} for key, edges in links.items()}
        results = {}
        for (comm, op), edges in sorted(links.items()):
            missing = set(missing_by_op[comm, op])
            leaves, cycle = trace_frontier((comm, op), predecessors)
            unresolved = missing - {rank for rank, _, _, _ in edges}
            item = {
                'category': 'cross_domain', 'kind': 'witnessed_wait', 'comm_hash': comm, 'op_count': op,
                'links': [{'waiter_rank': rank, 'comm_hash': upstream, 'op_count': up_op, 'rank': up_rank}
                          for rank, upstream, up_op, up_rank in sorted(edges)],
                'upstream_candidates': [{'comm_hash': upstream, 'op_count': up_op}
                                        for upstream, up_op in ([] if cycle else leaves)],
                'unresolved_ranks': sorted(unresolved),
            }
            if cycle:
                item.update(presentation='unresolved', reason='cyclic_wait_graph')
            if pipeline is not None and not unresolved and not cycle:
                # Verify full coverage at every hop, including intermediate waiters.
                stack, visited, valid = [(comm, op)], set(), True
                while stack:
                    current_key = stack.pop()
                    if current_key in visited:
                        continue
                    visited.add(current_key)
                    if current_key not in predecessors:
                        continue
                    missing_here = set(missing_by_op[current_key])
                    if missing_here != {r for r, _, _, _ in links[current_key]}:
                        valid = False
                        break
                    stack.extend(predecessors[current_key])
                if valid:
                    pipeline.extend_frontier(item)
            if self.reported.get((comm, op)) != item:
                emit(item)
            results[(comm, op)] = item
        for comm, op in sorted(self.reported.keys() - results.keys()):
            emit({'category': 'cross_domain', 'kind': 'attribution_cleared', 'comm_hash': comm, 'op_count': op})
        self.reported = results
