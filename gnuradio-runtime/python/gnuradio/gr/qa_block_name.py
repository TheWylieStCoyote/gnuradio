#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


from gnuradio import gr, gr_unittest
import numpy
import time

F32 = [numpy.float32]


class default_basic(gr.basic_block):
    def __init__(self):
        super().__init__(in_sig=F32, out_sig=F32)


class default_sync(gr.sync_block):
    def __init__(self, name=None):
        super().__init__(name, in_sig=F32, out_sig=F32)


class default_sync_child(default_sync):
    pass


class default_decim(gr.decim_block):
    def __init__(self):
        super().__init__(in_sig=F32, out_sig=F32, decim=2)


class default_interp(gr.interp_block):
    def __init__(self):
        super().__init__(in_sig=F32, out_sig=F32, interp=3)


class logging_default(gr.sync_block):
    def __init__(self):
        super().__init__(out_sig=F32)
        self.logger.info("Initialized")


class counting_source(gr.sync_block):
    """Produces the numbers 0 .. total - 1, then stops the flowgraph."""

    def __init__(self, total):
        super().__init__(out_sig=F32)
        self.total = total
        self.produced = 0

    def work(self, _, output_items):
        out = output_items[0]
        n = min(len(out), self.total - self.produced)
        if n == 0:
            return -1
        out[:n] = numpy.arange(self.produced, self.produced + n)
        self.produced += n
        return n


class collecting_sink(gr.sync_block):
    def __init__(self):
        super().__init__(in_sig=F32)
        self.data = []

    def work(self, input_items, _):
        self.data.extend(input_items[0].tolist())
        return len(input_items[0])


class test_block_name(gr_unittest.TestCase):

    def test_001_default_name_basic_block(self):
        blk = default_basic()
        self.assertEqual(blk.name(), "default_basic")

    def test_002_default_name_sync_block(self):
        blk = default_sync()
        self.assertEqual(blk.name(), "default_sync")

    def test_003_default_name_decim_block(self):
        blk = default_decim()
        self.assertEqual(blk.name(), "default_decim")
        self.assertEqual(blk.relative_rate(), 0.5)

    def test_004_default_name_interp_block(self):
        blk = default_interp()
        self.assertEqual(blk.name(), "default_interp")
        self.assertEqual(blk.relative_rate(), 3.0)

    def test_030_both_signatures_omitted_with_work(self):
        # A class that defines work but gives no signature at all forgot
        # them: an error, not a block without ports that is never called.
        class forgot(gr.sync_block):
            def work(self, input_items, output_items):
                return 0

        class forgot_general(gr.basic_block):
            def general_work(self, input_items, output_items):
                return 0

        for call, text in ((forgot, "forgot 'forgot': in_sig and out_sig are missing, but the class defines work()"),
                           (lambda: forgot("named"), "forgot 'named': in_sig and out_sig are missing"),
                           (forgot_general, "forgot_general 'forgot_general': in_sig and out_sig are missing, "
                                            "but the class defines general_work()")):
            with self.assertRaises(TypeError) as raised:
                call()
            self.assertIn(text, str(raised.exception))
        # One signature, or None, says what is meant
        self.assertEqual(list(forgot(in_sig=F32).in_sig()), [numpy.dtype(numpy.float32)])
        self.assertEqual(list(forgot(in_sig=F32).out_sig()), [])
        self.assertEqual(list(forgot("named", None, None).in_sig()), [])
        self.assertEqual(list(forgot_general(out_sig=None).out_sig()), [])

    def test_005_base_classes_used_directly(self):
        # Without a derived class, the base class is the class of the instance
        blocks = [gr.basic_block(), gr.sync_block(), gr.decim_block(decim=2), gr.interp_block(interp=2)]
        self.assertEqual([blk.name() for blk in blocks],
                         ["basic_block", "sync_block", "decim_block", "interp_block"])
        # ... and omitted signatures mean no ports
        for blk in blocks:
            self.assertEqual(list(blk.in_sig()), [])
            self.assertEqual(list(blk.out_sig()), [])
            self.assertEqual(blk.input_signature().max_streams(), 0)
            self.assertEqual(blk.output_signature().max_streams(), 0)

    def test_006_subclass_gets_its_own_name(self):
        parent = default_sync()
        child = default_sync_child()
        self.assertEqual(parent.name(), "default_sync")
        self.assertEqual(child.name(), "default_sync_child")

    def test_007_nested_class_name_is_not_dotted(self):
        class nested(gr.sync_block):
            pass

        blk = nested()
        self.assertIn(".", nested.__qualname__)
        self.assertEqual(blk.name(), "nested")

    def test_008_explicit_name_is_used(self):
        positional = default_sync("chosen name")
        keyword = default_sync(name="other name")
        direct_keyword = gr.sync_block(name="kw", in_sig=F32, out_sig=F32)
        self.assertEqual(positional.name(), "chosen name")
        self.assertEqual(keyword.name(), "other name")
        self.assertEqual(direct_keyword.name(), "kw")

    def test_009_name_none_is_the_default(self):
        blocks = [default_sync(None),
                  default_sync(name=None),
                  gr.basic_block(None, F32, F32),
                  gr.decim_block(None, F32, F32, 2)]
        self.assertEqual([blk.name() for blk in blocks],
                         ["default_sync", "default_sync", "basic_block", "decim_block"])

    def test_010_empty_name_is_kept(self):
        positional = default_sync("")
        keyword = gr.basic_block(name="", in_sig=None, out_sig=None)
        self.assertEqual(positional.name(), "")
        self.assertEqual(keyword.name(), "")

    def test_011_positional_legacy_forms(self):
        basic = gr.basic_block("basic", F32, F32)
        sync = gr.sync_block("sync", F32, F32)
        decim = gr.decim_block("decim", F32, F32, 4)
        interp = gr.interp_block("interp", F32, F32, 5)
        gateway = gr.gateway.gateway_block("gateway", F32, F32, gr.GW_BLOCK_SYNC)
        self.assertEqual([blk.name() for blk in (basic, sync, decim, interp, gateway)],
                         ["basic", "sync", "decim", "interp", "gateway"])
        self.assertEqual(decim.relative_rate(), 0.25)
        self.assertEqual(interp.relative_rate(), 5.0)
        for blk in (basic, sync, decim, interp, gateway):
            self.assertEqual(list(blk.in_sig()), [numpy.dtype(numpy.float32)])
            self.assertEqual(list(blk.out_sig()), [numpy.dtype(numpy.float32)])

    def test_012_keyword_and_mixed_legacy_forms(self):
        basic = gr.basic_block(name="basic", in_sig=None, out_sig=F32)
        sync = gr.sync_block("sync", out_sig=[], in_sig=F32)
        decim = gr.decim_block("decim", F32, F32, decim=4)
        interp = gr.interp_block(name="interp", in_sig=F32, out_sig=F32, interp=5)
        self.assertEqual([blk.name() for blk in (basic, sync, decim, interp)],
                         ["basic", "sync", "decim", "interp"])
        self.assertEqual(decim.relative_rate(), 0.25)
        self.assertEqual(interp.relative_rate(), 5.0)
        self.assertEqual(list(basic.in_sig()), [])
        self.assertEqual(list(basic.out_sig()), [numpy.dtype(numpy.float32)])
        self.assertEqual(list(sync.in_sig()), [numpy.dtype(numpy.float32)])
        self.assertEqual(list(sync.out_sig()), [])

    def test_013_missing_rate_raises(self):
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'decim'"):
            gr.decim_block("decim", F32, F32)
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'decim'"):
            gr.decim_block(in_sig=F32, out_sig=F32)
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'interp'"):
            gr.interp_block("interp", F32, F32)
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'interp'"):
            gr.interp_block(in_sig=F32, out_sig=F32)
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'block_type'"):
            gr.gateway.gateway_block("gateway", F32, F32)

    def test_014_non_string_name_raises(self):
        # The likely mistake once the name is optional: signatures passed
        # where the name is expected
        with self.assertRaisesRegex(TypeError, "block name must be a str .* not list"):
            gr.sync_block(F32, F32)
        with self.assertRaisesRegex(TypeError, "block name must be a str .* not int"):
            gr.basic_block(5, F32, F32)
        with self.assertRaisesRegex(TypeError, "block name must be a str .* not list"):
            gr.decim_block(F32, F32, 2)
        with self.assertRaisesRegex(TypeError, "block name must be a str .* not list"):
            gr.interp_block(name=F32, interp=2)

    def test_015_default_name_in_logger_and_symbol_name(self):
        backend = gr.dictionary_logger_backend()
        gr.logging().add_default_sink(backend)
        old_level = gr.logging().default_level()
        gr.logging().set_default_level(gr.log_levels.info)
        try:
            blk = logging_default()
            time.sleep(0.1)
        finally:
            gr.logging().set_default_level(old_level)
        self.assertEqual(blk.name(), "logging_default")
        self.assertTrue(blk.symbol_name().startswith("logging_default"), blk.symbol_name())
        self.assertIn("logging_default", backend.get_map())
        self.assertEqual([entry[1] for entry in backend.get_map()["logging_default"]], ["Initialized"])

    def test_016_default_named_blocks_run(self):
        total = 1000
        tb = gr.top_block()
        src = counting_source(total)
        snk = collecting_sink()
        tb.connect(src, snk)
        tb.run()
        self.assertEqual(src.name(), "counting_source")
        self.assertEqual(snk.name(), "collecting_sink")
        self.assertEqual(snk.data, list(range(total)))


if __name__ == "__main__":
    gr_unittest.run(test_block_name)
