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
from gnuradio.gr import gateway
import ctypes
import numpy
import time

NITEMS = 16
WORK_HINT = 'it must return the number of output items produced as an int, e.g. "return len(output_items[0])"'
FORECAST_HINT = 'it must return a list with the number of items required on each input as an int, ' \
    'e.g. "return [noutput_items] * ninputs"'


def make_block(base, result, in_sig=(numpy.float32,), out_sig=(numpy.float32,), **kwargs):
    """
    Make a block of the given kind whose work function returns result
    """
    class my_block(base):
        def __init__(self):
            base.__init__(self, "my block", list(in_sig), list(out_sig), **kwargs)

        def work(self, input_items, output_items):
            return result

    if base is gr.basic_block:
        my_block.general_work = my_block.work
        del my_block.work
    return my_block()


def call_work(blk, ninputs=1, noutputs=1):
    """
    Call the function that the C++ side of the gateway calls for work,
    with the same kind of arguments, but without a flowgraph.
    """
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    buffers = [numpy.zeros(4 * NITEMS, numpy.float32) for _ in range(ninputs + noutputs)]
    capsules = [new_capsule(buf.ctypes.data, None, None) for buf in buffers]
    return blk.handle_general_work(NITEMS, [NITEMS] * ninputs, capsules[:ninputs], capsules[ninputs:])


class test_work_errors(gr_unittest.TestCase):
    """
    The checks, called the way the C++ side calls them
    """

    def test_001_sync_returns_none(self):
        blk = make_block(gr.sync_block, None)
        with self.assertRaises(TypeError) as caught:
            call_work(blk)
        self.assertEqual(str(caught.exception),
                         "my_block (sync_block 'my block'): work() returned None; " + WORK_HINT)
        # Before, this was a plain TypeError from comparing None with 0
        self.assertIs(type(caught.exception), TypeError)

    def test_002_decim_interp_return_none(self):
        for base, kwargs in ((gr.decim_block, {"decim": 2}), (gr.interp_block, {"interp": 2})):
            with self.subTest(base.__name__):
                blk = make_block(base, None, **kwargs)
                with self.assertRaises(TypeError) as caught:
                    call_work(blk)
                self.assertEqual(str(caught.exception), "my_block ({} 'my block'): work() returned None; {}".format(
                    base.__name__, WORK_HINT))

    def test_003_basic_returns_none(self):
        blk = make_block(gr.basic_block, None)
        # Before, this failed in C++ with a cast error, which is a
        # RuntimeError for Python. It is a TypeError as well now.
        with self.assertRaises(RuntimeError) as caught:
            call_work(blk)
        self.assertIsInstance(caught.exception, TypeError)
        self.assertEqual(str(caught.exception),
                         "my_block (basic_block 'my block'): general_work() returned None; " + WORK_HINT)

    def test_004_sync_returns_no_integer(self):
        # The second entry is the type of the error before the check
        # was there
        for result, before, text in ((2.0, TypeError, "2.0 (of type float)"),
                                     (0.0, RuntimeError, "0.0 (of type float)"),
                                     ([NITEMS], TypeError, "[16] (of type list)"),
                                     ((NITEMS,), TypeError, "(16,) (of type tuple)"),
                                     ("16", TypeError, "'16' (of type str)"),
                                     (numpy.float64(2), TypeError, "(of type float64)"),
                                     (numpy.arange(4), ValueError, "array([0, 1, 2, 3]) (of type ndarray)"),
                                     (numpy.zeros(1000), ValueError, "... (of type ndarray)")):
            with self.subTest(result=result):
                blk = make_block(gr.sync_block, result)
                with self.assertRaises(before) as caught:
                    call_work(blk)
                message = str(caught.exception)
                self.assertTrue(message.startswith("my_block (sync_block 'my block'): work() returned "), message)
                self.assertIn(text + "; ", message)
                self.assertTrue(message.endswith(WORK_HINT), message)
                self.assertLess(len(message), 250)

    def test_005_basic_returns_no_integer(self):
        for result in (2.0, [NITEMS], (NITEMS,), "16", numpy.float64(2), numpy.arange(4), 1j, {}):
            with self.subTest(result=result):
                blk = make_block(gr.basic_block, result)
                with self.assertRaises(RuntimeError) as caught:
                    call_work(blk)
                self.assertIsInstance(caught.exception, TypeError)
                self.assertIn("my_block (basic_block 'my block'): general_work() returned ", str(caught.exception))
                self.assertIn("(of type {}); ".format(type(result).__name__), str(caught.exception))

    def test_006_sink_is_told_to_count_input_items(self):
        blk = make_block(gr.sync_block, None, out_sig=())
        with self.assertRaises(TypeError) as caught:
            call_work(blk, noutputs=0)
        self.assertEqual(str(caught.exception),
                         "my_block (sync_block 'my block'): work() returned None; it must return the number "
                         'of output items produced as an int, e.g. "return len(input_items[0])"')

    def test_007_basic_valid_results_are_passed_on(self):
        # All of these are accepted by the C++ side, so they have to
        # get there as they are.
        for result in (NITEMS, 1, 0, -1, -2, True, False, numpy.int64(NITEMS), numpy.int32(NITEMS),
                       numpy.uint8(3), numpy.int64(-1), numpy.float32(4), numpy.array(4)):
            with self.subTest(result=result):
                blk = make_block(gr.basic_block, result)
                self.assertIs(call_work(blk), result)

    def test_008_sync_valid_results_are_passed_on(self):
        # Without a flowgraph nothing can be consumed, hence only the
        # values for which a sync block does not consume
        for base, kwargs in ((gr.sync_block, {}), (gr.decim_block, {"decim": 2}), (gr.interp_block, {"interp": 2})):
            for result in (0, -1, -2, False, numpy.int64(0), numpy.int32(-1)):
                with self.subTest(base=base.__name__, result=result):
                    blk = make_block(base, result, **kwargs)
                    self.assertIs(call_work(blk), result)

    def test_009_values_left_alone(self):
        # Too many items and other negative numbers are accepted by the
        # scheduler, so they are none of our business.
        for result in (NITEMS + 1, 100 * NITEMS, -3, -100):
            with self.subTest(result=result):
                blk = make_block(gr.basic_block, result)
                self.assertIs(call_work(blk), result)

    def test_010_int_castable(self):
        class with_index(object):
            def __index__(self):
                return 3

        class with_int(object):
            def __int__(self):
                return 3

        for value in (0, -1, 5, True, 2**31 - 1, -2**31, numpy.int64(5), numpy.uint16(5),
                      numpy.float32(5), numpy.array(5), with_index(), with_int()):
            self.assertTrue(gateway._int_castable(value), repr(value))
        for value in (None, 5.0, numpy.float64(5), 2**31, -2**31 - 1, numpy.int64(2**40), "5", b"5", [5], (5,),
                      {}, 5j, numpy.arange(3), numpy.float32("inf"), object()):
            self.assertFalse(gateway._int_castable(value), repr(value))

    def test_011_work_not_implemented(self):
        class no_work(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "nothing", [numpy.float32], [numpy.float32])

        with self.assertRaises(NotImplementedError) as caught:
            call_work(no_work())
        self.assertEqual(str(caught.exception),
                         "no_work (sync_block 'nothing'): work not implemented; every sync_block must define "
                         "work(self, input_items, output_items)")

    def test_012_general_work_not_implemented(self):
        class no_work(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "nothing", [numpy.float32], [numpy.float32])

        with self.assertRaises(NotImplementedError) as caught:
            call_work(no_work())
        self.assertEqual(str(caught.exception),
                         "no_work (basic_block 'nothing'): general work not implemented; every basic_block must define "
                         "general_work(self, input_items, output_items)")

    def test_013_the_other_work_is_implemented(self):
        class wrong_basic(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "wrong", [numpy.float32], [numpy.float32])

            def work(self, input_items, output_items):
                return len(output_items[0])

        class wrong_decim(gr.decim_block):
            def __init__(self):
                gr.decim_block.__init__(self, "wrong", [numpy.float32], [numpy.float32], 4)

            def general_work(self, input_items, output_items):
                return len(output_items[0])

        with self.assertRaisesRegex(NotImplementedError, r"^wrong_basic \(basic_block 'wrong'\): general work not "
                                    r"implemented; every basic_block must define general_work\(.*\) \(it defines "
                                    r"work\(\), which only a sync_block, decim_block or interp_block uses\)$"):
            call_work(wrong_basic())
        with self.assertRaisesRegex(NotImplementedError, r"^wrong_decim \(decim_block 'wrong'\): work not "
                                    r"implemented; every decim_block must define work\(.*\) \(it defines "
                                    r"general_work\(\), which only a basic_block uses\)$"):
            call_work(wrong_decim())

    def test_014_forecast_errors(self):
        blk = make_block(gr.basic_block, 0, in_sig=(numpy.float32, numpy.float32))
        for result, text in ((None, "None"),
                             (NITEMS, "16 (of type int)"),
                             ("ab", "'ab' (of type str)"),
                             ([], "only 0 of the 2 entries needed"),
                             ([NITEMS], "only 1 of the 2 entries needed"),
                             ((NITEMS,), "only 1 of the 2 entries needed"),
                             (numpy.array([NITEMS]), "only 1 of the 2 entries needed"),
                             ([NITEMS, None], "None for input 1"),
                             ([1.5, NITEMS], "1.5 (of type float) for input 0"),
                             ((NITEMS, "x"), "'x' (of type str) for input 1")):
            with self.subTest(result=result):
                blk.forecast = lambda noutput_items, ninputs: result
                # Before, this was a cast error in C++, or undefined
                # behaviour for the lists which are too short
                with self.assertRaises(RuntimeError) as caught:
                    blk.handle_forecast(NITEMS, 2)
                self.assertIsInstance(caught.exception, TypeError)
                self.assertIsInstance(caught.exception, ValueError)
                self.assertEqual(str(caught.exception), "my_block (basic_block 'my block'): forecast() returned {}; {}"
                                 .format(text, FORECAST_HINT))

    def test_015_forecast_valid_results_are_passed_on(self):
        blk = make_block(gr.basic_block, 0, in_sig=(numpy.float32, numpy.float32))
        self.assertEqual(blk.handle_forecast(NITEMS, 2), [NITEMS, NITEMS])
        self.assertEqual(blk.handle_forecast(NITEMS, 0), [])
        for result in ([1, 2], [0, 0], (1, 2), [1, 2, 3], [numpy.int64(1), True], numpy.array([1, 2]), range(2),
                       # not usable, but not understood here either: left to the C++ side
                       (n for n in (1, 2)), {1, 2}):
            with self.subTest(result=result):
                blk.forecast = lambda noutput_items, ninputs: result
                self.assertIs(blk.handle_forecast(NITEMS, 2), result)
        self.assertEqual(make_block(gr.decim_block, 0, decim=2).handle_forecast(NITEMS, 1), [NITEMS * 2])
        self.assertEqual(make_block(gr.interp_block, 0, interp=2).handle_forecast(NITEMS, 1), [NITEMS // 2])

    def test_016_io_signature_errors(self):
        class bad_sig(gr.sync_block):
            def __init__(self, in_sig, out_sig):
                gr.sync_block.__init__(self, "bad", in_sig, out_sig)

        hint = "_sig must be a list of numpy types, e.g. [numpy.float32]"
        for in_sig, out_sig, text in (
                (["nonsense"], None, "in_sig[0]='nonsense' is not a numpy type (data type 'nonsense' not understood)"),
                ([numpy.float32], [numpy.float32, "bogus"], "out_sig[1]='bogus' is not a numpy type ("),
                ([numpy.int8, numpy.int8, object()], [], "in_sig[2]=<object object at "),
                (numpy.float32, None, "in_sig=<class 'numpy.float32'> is not a list"),
                (None, 7, "out_sig=7 is not a list")):
            with self.subTest(in_sig=in_sig, out_sig=out_sig):
                with self.assertRaises(TypeError) as caught:
                    bad_sig(in_sig, out_sig)
                self.assertIs(type(caught.exception), TypeError)
                message = str(caught.exception)
                self.assertTrue(message.startswith("bad_sig ('bad'): " + text), message)
                self.assertTrue(message.endswith(text[:text.index("_sig")] + hint), message)
                # what numpy or Python had to say is not lost
                self.assertIsInstance(caught.exception.__cause__, TypeError)

    def test_017_io_signatures_unaffected(self):
        for in_sig, out_sig, in_sizes, out_sizes in (
                (None, None, [], []),
                ([], (), [], []),
                ([numpy.float32], [numpy.complex64], [4], [8]),
                (["f4", "u1"], ("int16",), [4, 1], [2]),
                ([(numpy.float32, 4)], [numpy.dtype("c8")], [16], [8]),
                (gr.py_io_signature(1, 2, [numpy.int16]), [numpy.float64], [2, 2], [8])):
            with self.subTest(in_sig=in_sig, out_sig=out_sig):
                blk = gr.sync_block("fine", in_sig, out_sig)
                self.assertEqual([dtype.itemsize for dtype in blk.in_sig()], in_sizes)
                self.assertEqual([dtype.itemsize for dtype in blk.out_sig()], out_sizes)
                self.assertEqual(blk.input_signature().max_streams(), len(in_sizes))
                self.assertEqual(blk.output_signature().max_streams(), len(out_sizes))


class source(gr.sync_block):
    """
    Produce a fixed number of ones, then say that we are done
    """

    def __init__(self, nitems):
        gr.sync_block.__init__(self, "source", in_sig=None, out_sig=[numpy.float32])
        self.remaining = nitems

    def work(self, input_items, output_items):
        if self.remaining == 0:
            return -1
        nitems = min(self.remaining, len(output_items[0]))
        output_items[0][:nitems] = 1
        self.remaining -= nitems
        return nitems


class sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "sink", in_sig=[numpy.float32], out_sig=None)
        self.count = 0
        self.total = 0

    def work(self, input_items, output_items):
        self.count += len(input_items[0])
        self.total += float(input_items[0].sum())
        return len(input_items[0])


class test_work_errors_flowgraph(gr_unittest.TestCase):
    """
    The same, in a flowgraph: there the errors end up in the log.
    """
    NITEMS = 20000
    TIMEOUT = 10.0

    def setUp(self):
        gr.logging().set_default_level(gr.log_levels.info)
        self.backend = gr.dictionary_logger_backend()
        gr.logging().add_default_sink(self.backend)

    def logged_errors(self):
        return [entry[1] for entry in self.backend.get_map().get("thread_body_wrapper", [])]

    def run_flowgraph(self, blk, done):
        """
        Run source -> blk -> sink until done() or the timeout. A block
        that raised does not let the flowgraph finish, so stop it.
        """
        self.src, self.blk, self.snk = source(self.NITEMS), blk, sink()
        self.tb = gr.top_block("work errors")
        self.tb.connect(self.src, self.blk, self.snk)
        self.tb.start()
        deadline = time.monotonic() + self.TIMEOUT
        while not done() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.tb.stop()
        self.tb.wait()
        self.assertTrue(done(), "flowgraph did not get there in time")

    def run_faulty(self, blk):
        """
        Run a flowgraph with a block that fails; return the logged line
        """
        self.run_flowgraph(blk, self.logged_errors)
        errors = self.logged_errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertEqual(self.snk.count, 0)
        return errors[0]

    def test_001_sync_returns_none(self):
        error = self.run_faulty(make_block(gr.sync_block, None))
        # The first line is the message, then follows where it came from
        first_line = error.split("\n")[0]
        self.assertTrue(first_line.startswith("ERROR thread["), first_line)
        self.assertTrue(first_line.endswith("<block my block({})>]: TypeError: my_block (sync_block 'my block'): "
                                            "work() returned None; {}".format(self.blk.unique_id(), WORK_HINT)),
                        first_line)
        self.assertIn("gateway.py", error)

    def test_002_basic_returns_float(self):
        error = self.run_faulty(make_block(gr.basic_block, 2.0))
        self.assertIn("]: _block_return_error: my_block (basic_block 'my block'): general_work() returned "
                      "2.0 (of type float); " + WORK_HINT + "\n", error)
        self.assertNotIn("Unable to cast", error)

    def test_003_work_not_implemented(self):
        class no_work(gr.interp_block):
            def __init__(self):
                gr.interp_block.__init__(self, "nothing", [numpy.float32], [numpy.float32], 2)

        error = self.run_faulty(no_work())
        self.assertIn("]: NotImplementedError: no_work (interp_block 'nothing'): work not implemented; "
                      "every interp_block must define work(self, input_items, output_items)\n", error)

    def test_004_forecast_too_short(self):
        blk = make_block(gr.basic_block, 0)
        blk.forecast = lambda noutput_items, ninputs: []
        error = self.run_faulty(blk)
        self.assertIn("]: _block_return_error: my_block (basic_block 'my block'): forecast() returned "
                      "only 0 of the 1 entries needed; " + FORECAST_HINT + "\n", error)

    def test_005_correct_blocks(self):
        def copy(input_items, output_items):
            nitems = min(len(input_items[0]), len(output_items[0]))
            output_items[0][:nitems] = input_items[0][:nitems]
            return nitems

        class sync(gr.sync_block):
            def __init__(self, convert):
                gr.sync_block.__init__(self, "sync", [numpy.float32], [numpy.float32])
                self.convert = convert

            def work(self, input_items, output_items):
                return self.convert(copy(input_items, output_items))

        class decim(gr.decim_block):
            def __init__(self, convert):
                gr.decim_block.__init__(self, "decim", [numpy.float32], [numpy.float32], 2)
                self.convert = convert

            def work(self, input_items, output_items):
                output_items[0][:] = input_items[0][::2][:len(output_items[0])]
                return self.convert(len(output_items[0]))

        class interp(gr.interp_block):
            def __init__(self, convert):
                gr.interp_block.__init__(self, "interp", [numpy.float32], [numpy.float32], 2)
                self.convert = convert

            def work(self, input_items, output_items):
                output_items[0][:] = 1
                return self.convert(len(output_items[0]))

        class basic(gr.basic_block):
            def __init__(self, convert):
                gr.basic_block.__init__(self, "basic", [numpy.float32], [numpy.float32])
                self.convert = convert

            def general_work(self, input_items, output_items):
                nitems = copy(input_items, output_items)
                self.consume_each(nitems)
                return self.convert(nitems)

        for cls, expected in ((sync, self.NITEMS), (decim, self.NITEMS // 2), (interp, self.NITEMS * 2),
                              (basic, self.NITEMS)):
            for convert in (int, numpy.int64, numpy.int32):
                with self.subTest(block=cls.__name__, convert=convert.__name__):
                    self.run_flowgraph(cls(convert), lambda: self.snk.count >= expected)
                    self.assertEqual(self.snk.count, expected)
                    self.assertEqual(self.snk.total, expected)
                    self.assertEqual(self.src.remaining, 0)
        self.assertEqual(self.logged_errors(), [])


if __name__ == '__main__':
    gr_unittest.run(test_work_errors)
