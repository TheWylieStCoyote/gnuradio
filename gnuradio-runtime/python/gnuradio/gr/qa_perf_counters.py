#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import math
import os

import numpy as np

from gnuradio import gr, gr_unittest

# The performance counters are switched on by the preference
# "[PerfCounters] on", which the scheduler reads when a flowgraph is started.
# gr.prefs() makes a new preferences object and not the one the runtime uses,
# so the environment variable is the way to set it from here.
PC_ENV = "GR_CONF_PERFCOUNTERS_ON"

SCALAR_KEYS = [
    "noutput_items", "noutput_items_avg", "noutput_items_var",
    "nproduced", "nproduced_avg", "nproduced_var",
    "work_time", "work_time_avg", "work_time_var", "work_time_total",
    "throughput_avg",
]

LIST_KEYS = [
    "input_buffers_full", "input_buffers_full_avg", "input_buffers_full_var",
    "output_buffers_full", "output_buffers_full_avg", "output_buffers_full_var",
]

# In the order perf_counters() returns them
KEYS = [
    "noutput_items", "noutput_items_avg", "noutput_items_var",
    "nproduced", "nproduced_avg", "nproduced_var",
    "input_buffers_full", "input_buffers_full_avg", "input_buffers_full_var",
    "output_buffers_full", "output_buffers_full_avg", "output_buffers_full_var",
    "work_time", "work_time_avg", "work_time_var", "work_time_total",
    "throughput_avg",
]

N_ITEMS = 50000


class ramp_source(gr.sync_block):
    def __init__(self, nitems):
        gr.sync_block.__init__(self, name="ramp_source", in_sig=None, out_sig=[np.float32])
        self.nitems = nitems
        self.offset = 0

    def work(self, input_items, output_items):
        n = min(len(output_items[0]), self.nitems - self.offset)
        if n == 0:
            return -1
        output_items[0][:n] = np.arange(self.offset, self.offset + n)
        self.offset += n
        return n


class pass_through(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, name="pass_through", in_sig=[np.float32], out_sig=[np.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class counting_sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, name="counting_sink", in_sig=[np.float32], out_sig=None)
        self.count = 0

    def work(self, input_items, output_items):
        self.count += len(input_items[0])
        return len(input_items[0])


def same(a, b):
    """Equality that also holds for NaN, which a variance can be"""
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (math.isnan(a) and math.isnan(b))


class test_perf_counters(gr_unittest.TestCase):

    def setUp(self):
        self.saved_env = os.environ.get(PC_ENV)
        os.environ[PC_ENV] = "True"
        self.tb = gr.top_block()
        self.src = ramp_source(N_ITEMS)
        self.thru = pass_through()
        self.snk = counting_sink()

    def tearDown(self):
        self.tb = None
        if self.saved_env is None:
            os.environ.pop(PC_ENV, None)
        else:
            os.environ[PC_ENV] = self.saved_env

    def run_flowgraph(self):
        self.tb.connect(self.src, self.thru, self.snk)
        self.tb.run()
        self.assertEqual(self.snk.count, N_ITEMS)

    def assert_matches_pc_methods(self, blk):
        counters = blk.perf_counters()
        for key in KEYS:
            expected = getattr(blk, "pc_" + key)()
            self.assertTrue(same(counters[key], expected),
                            "{}: {!r} != {!r}".format(key, counters[key], expected))

    def assert_value_types(self, counters):
        for key in SCALAR_KEYS:
            self.assertIs(type(counters[key]), float, key)
        for key in LIST_KEYS:
            self.assertIs(type(counters[key]), list, key)
            for value in counters[key]:
                self.assertIs(type(value), float, key)

    def test_001_method_is_on_block(self):
        self.assertTrue(hasattr(gr.block, "perf_counters"))
        self.assertFalse(hasattr(gr.basic_block, "perf_counters"))
        self.assertIn("pc_", gr.block.perf_counters.__doc__)

    def test_002_method_on_gateway_and_python_block(self):
        # The C++ object of a Python block is a block_gateway, a gr.block
        self.assertIsInstance(self.thru.gateway, gr.block)
        self.assertIsInstance(self.thru.to_basic_block(), gr.block)
        self.assertEqual(list(self.thru.gateway.perf_counters()), KEYS)
        self.assertEqual(list(self.thru.to_basic_block().perf_counters()), KEYS)
        # The Python block forwards to it
        self.assertEqual(list(self.thru.perf_counters()), KEYS)

    def test_003_keys_cover_all_pc_methods(self):
        # Every pc_*() counter of gr.block has a key and the other way round.
        # setup_pc_rpc, is_pc_rpc_set and no_pc_rpc are not counters.
        pc_methods = sorted(name[3:] for name in dir(gr.block) if name.startswith("pc_"))
        self.assertEqual(pc_methods, sorted(KEYS))
        self.assertEqual(sorted(SCALAR_KEYS + LIST_KEYS), sorted(KEYS))

    def test_004_never_ran_keys_and_order(self):
        counters = self.thru.perf_counters()
        self.assertIs(type(counters), dict)
        self.assertEqual(list(counters.keys()), KEYS)

    def test_005_never_ran_values(self):
        # Without a block detail the pc_*() methods return 0 and a list
        # holding a single 0, whatever the number of ports.
        for blk in (self.src, self.thru, self.snk):
            counters = blk.perf_counters()
            self.assert_value_types(counters)
            for key in SCALAR_KEYS:
                self.assertEqual(counters[key], 0.0, key)
            for key in LIST_KEYS:
                self.assertEqual(counters[key], [0.0], key)
            self.assert_matches_pc_methods(blk)

    def test_006_connected_but_not_started(self):
        self.tb.connect(self.src, self.thru, self.snk)
        self.assertEqual(list(self.thru.perf_counters()), KEYS)
        self.assert_matches_pc_methods(self.thru)

    def test_007_keys_and_types_after_run(self):
        self.run_flowgraph()
        for blk in (self.src, self.thru, self.snk):
            counters = blk.perf_counters()
            self.assertEqual(list(counters.keys()), KEYS)
            self.assert_value_types(counters)

    def test_008_list_lengths_are_port_counts(self):
        self.run_flowgraph()
        for blk, ninputs, noutputs in ((self.src, 0, 1), (self.thru, 1, 1), (self.snk, 1, 0)):
            counters = blk.perf_counters()
            for key in LIST_KEYS:
                expected = ninputs if key.startswith("input") else noutputs
                self.assertEqual(len(counters[key]), expected, "{} {}".format(blk.name(), key))

    def test_009_values_equal_pc_methods_after_run(self):
        self.run_flowgraph()
        for blk in (self.src, self.thru, self.snk):
            self.assert_matches_pc_methods(blk)

    def test_010_stable_when_stopped(self):
        self.run_flowgraph()
        for blk in (self.src, self.thru, self.snk):
            first = blk.perf_counters()
            second = blk.perf_counters()
            self.assertIsNot(first, second)
            for key in KEYS:
                self.assertTrue(same(first[key], second[key]), key)

    def test_011_counters_are_updated_when_enabled(self):
        if not gr.prefs().get_bool("PerfCounters", "on", False):
            self.skipTest("could not enable the performance counters")
        self.run_flowgraph()
        counters = self.thru.perf_counters()
        if counters["noutput_items_avg"] == 0.0 and counters["nproduced_avg"] == 0.0:
            self.skipTest("built without performance counters")
        # The last work call of a sync block with an input produced something
        self.assertGreater(counters["noutput_items"], 0.0)
        self.assertGreater(counters["nproduced"], 0.0)
        self.assertGreater(counters["nproduced_avg"], 0.0)
        self.assertGreater(counters["work_time"], 0.0)
        self.assertGreater(counters["work_time_total"], 0.0)
        self.assertGreaterEqual(counters["work_time_total"], counters["work_time"])
        for key in ("input_buffers_full", "output_buffers_full"):
            self.assertGreaterEqual(counters[key][0], 0.0)
            self.assertLessEqual(counters[key][0], 1.0)
        self.assertGreater(self.snk.perf_counters()["work_time_total"], 0.0)

    def test_012_counters_not_updated_when_disabled(self):
        os.environ[PC_ENV] = "False"
        self.run_flowgraph()
        for blk in (self.src, self.thru, self.snk):
            counters = blk.perf_counters()
            self.assertEqual(list(counters.keys()), KEYS)
            for key in ("noutput_items", "noutput_items_avg", "nproduced", "nproduced_avg",
                        "work_time", "work_time_avg", "throughput_avg"):
                self.assertEqual(counters[key], 0.0, key)
            self.assert_matches_pc_methods(blk)

    def test_013_after_reset_perf_counters(self):
        self.run_flowgraph()
        for blk in (self.src, self.thru, self.snk):
            blk.reset_perf_counters()
            counters = blk.perf_counters()
            self.assertEqual(list(counters.keys()), KEYS)
            self.assert_value_types(counters)
            self.assert_matches_pc_methods(blk)

    def test_014_reset_on_block_that_never_ran(self):
        self.thru.reset_perf_counters()
        counters = self.thru.perf_counters()
        for key in SCALAR_KEYS:
            self.assertEqual(counters[key], 0.0, key)


if __name__ == '__main__':
    gr_unittest.run(test_perf_counters)
