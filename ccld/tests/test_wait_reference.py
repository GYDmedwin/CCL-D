"""A proposed slow cohort cannot set its own reference dispersion."""
import unittest

from ccld.analyzer.ring_roles import bounded_wait_deficits
from ccld.analyzer.ring_wait import graph_wait_scores


def evidence(volumes, order):
    """Two reversed channels with the same independent outer witnesses."""
    ordered = list(order)
    events = {}
    for i, rank in enumerate(ordered):
        left, right = ordered[i-1], ordered[(i+1) % len(ordered)]
        amount = volumes[rank]
        channels = [dict(id=identifier, ring_prev=p, ring_next=n,
                         send_count=10, recv_count=10, wait_credit_spins=amount // 2,
                         wait_data_spins=amount - amount // 2)
                    for identifier, (p, n) in enumerate(((left, right), (right, left)))]
        events[rank] = dict(channels=channels, wait_probe=True)
    graph_wait_scores(events)
    undecided = set()
    confirmed = bounded_wait_deficits(events, dict.fromkeys(events, 'host'), (), .2,
                                      unresolved=undecided)
    return confirmed, undecided


class ReferenceTests(unittest.TestCase):
    def test_simultaneous_high_relay_and_low_cohort_do_not_mask_one_another(self):
        # Two adjacent and one isolated owner. A high relay moves the
        # all-rank absolute deviation while the matched majority stays tight.
        for scale in (1, 731):
            for shift in range(8):
                order = [(r + shift) % 8 for r in (2, 6, 3, 5, 7, 1, 4, 0)]
                vals = [4, 2, 80, 81, 0, 87, 95, 146]
                measures = {r: v * scale for r, v in zip(order, vals)}
                result, candidates = evidence(measures, order)
                self.assertEqual(result, {order[j]: 2 for j in (0, 1, 4)})
                self.assertFalse(candidates)

    def test_dispersed_reference_keeps_candidates(self):
        owners = [1, 3, 5]
        vals = [60, 0, 85, 0, 120, 0, 153, 240]
        result, candidates = evidence(dict(enumerate(vals)), range(8))
        self.assertFalse(result)
        self.assertEqual(candidates, set(owners))

    def test_half_the_members_cannot_define_a_strict_majority(self):
        vals = [100, 0] * 6
        self.assertEqual(evidence(dict(enumerate(vals)), range(len(vals))), ({}, set()))


if __name__ == '__main__':
    unittest.main()
