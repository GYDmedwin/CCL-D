import unittest
import rolling


class ReplayReasons(unittest.TestCase):
    def test_partial_exchange_and_stream_loss_are_independent(self):
        rows = [dict(category="exchange", exchange_status="incomplete",
                     op="AllToAllv", comm_hash="abcd", op_count=n, roots=[1],
                     observed_directions=4, expected_directions=12) for n in [7,9]]
        reasons = rolling.replay_issues(rows, [{}, {"rank_stream_losses":3}], {})
        self.assertEqual(reasons["rank_stream_losses"]["by_node"], {"1":3})
        self.assertEqual(reasons["exchange_incomplete"]["op_count"], 7)
        self.assertNotIn("roots", reasons["exchange_incomplete"])

    def test_complete_mismatch_remains_analyzable(self):
        row = dict(category="exchange", exchange_status="byte_mismatch", kind="H2")
        self.assertFalse(rolling.replay_issues([row], [{"source_drops":0}], {}))
        gap = dict(category="coverage_gap", comm_hash="a", op_count=2)
        self.assertEqual(set(rolling.replay_issues([gap], [{"source_drops":1}], {"b":"gap"})),
                         {"coverage_gap","source_drops","excluded_domain"})
