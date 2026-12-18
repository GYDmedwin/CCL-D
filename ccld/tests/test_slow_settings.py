"""Configuration parity across Dense, replay, calibration and live analysis."""
import argparse
import contextlib
import io
import os
import unittest
from unittest.mock import patch

from ccld.analyzer.ccld_analyze import Config, add_decision_arguments, decision_config
from ccld.analyzer.joint_live import LiveJoint
from ccld.analyzer.dp_prefix import DpPrefix
from ccld.analyzer.ring_wait import PairVotes
from ccld.tests import test_dp_prefix as cases


def cli(*flags):
    p = argparse.ArgumentParser()
    add_decision_arguments(p)
    return decision_config(p, p.parse_args(['--baseline-ms', '1', *flags]))


def dense():
    return LiveJoint('settings', {}, lambda _: None).cfg


def settings(cfg):
    return cfg.slow_threshold, cfg.repeats


@patch.dict(os.environ, {}, clear=True)
class SlowSettings(unittest.TestCase):
    def test_defaults_and_legacy(self):
        self.assertEqual(settings(cli()), (3, 2))
        self.assertEqual(settings(dense()), settings(Config()))
        self.assertEqual(cli('--slow-multiplier', '4'), cli('--slow-threshold', '3'))
        self.assertEqual(cli('--slow-threshold', '0').slow_threshold, 0)

    def test_dense_and_cli_resolve_once(self):
        os.environ.update(CCLD_SLOW_MULTIPLIER='2.5', CCLD_SLOW_REPEATS='3')
        before = dense()
        self.assertEqual(settings(cli()), (1.5, 3))
        self.assertEqual(settings(before), settings(cli()))
        os.environ.update(CCLD_SLOW_MULTIPLIER='6')
        self.assertEqual(settings(before), (1.5, 3))
        self.assertEqual(settings(dense()), (5, 3))

    def test_override_per_flag(self):
        os.environ.update(CCLD_SLOW_MULTIPLIER='bad', CCLD_SLOW_REPEATS='5')
        self.assertEqual(settings(cli('--slow-multiplier', '3')), (2, 5))
        os.environ.update(CCLD_SLOW_REPEATS='bad')
        self.assertEqual(settings(cli('--slow-threshold', '2', '--repeats', '1')), (2, 1))

    def test_invalid_cli(self):
        for argv in (['--slow-multiplier','3','--slow-threshold','2'],
                     ['--slow-multiplier','1'], ['--slow-threshold','-1'],
                     ['--slow-multiplier','inf'], ['--repeats','0']):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(*argv)

    def test_invalid_environment_fails_at_startup(self):
        for key, invalid in [('CCLD_SLOW_MULTIPLIER', ('0','1','-2','nan','Inf','','abc')),
                             ('CCLD_SLOW_REPEATS', ('0','-2','1.5','','bad'))]:
            for value in invalid:
                with self.subTest(key=key, value=value), patch.dict(os.environ, {key:value}):
                    with self.assertRaisesRegex(ValueError, key):
                        dense()
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        cli()

    def test_single_detection_cannot_invent_direction(self):
        os.environ['CCLD_SLOW_REPEATS'] = '1'
        vote = (None, 0, 'pair_post_entry_wait')
        first = PairVotes().refine({'kind':'S2', 'detections':1}, vote, 4, 2, dense().repeats)
        self.assertEqual((first['kind'],first['roots']), ('detected', []))

    def test_local_service_floor_independent(self):
        os.environ['CCLD_SLOW_MULTIPLIER'] = '6'
        for local, kinds in [('2.5', ['S2']), ('5', [])]:
            with self.subTest(local=local), patch.dict(os.environ, {'CCLD_DP_LOCAL_LIVE_MULTIPLIER':local}):
                case = cases.PrefixTest()
                case.setUp()
                for scale in case.p.scale.values():
                    scale.samples.clear()
                    scale.samples.extend([(0, 150_000_000)] * 3)
                case.steps()
                self.assertEqual([z['kind'] for z in case.out], kinds)
                self.assertEqual(dense().slow_threshold, 5)

    def test_local_bad_settings(self):
        os.environ['CCLD_DP_LOCAL_LIVE_MULTIPLIER'] = 'nan'
        with self.assertRaisesRegex(ValueError, 'CCLD_DP_LOCAL_LIVE_MULTIPLIER'):
            DpPrefix(None, {}, lambda _: None)

    def test_remote_live_uses_independent_clock_bounded_reference(self):
        os.environ.update(CCLD_DP_LOCAL_LIVE_MULTIPLIER='3000', CCLD_SLOW_MULTIPLIER='3000')
        case = cases.CrossNodePrefix('test_direction_without_admission')
        case.setUp()
        case.test_direction_without_admission()
