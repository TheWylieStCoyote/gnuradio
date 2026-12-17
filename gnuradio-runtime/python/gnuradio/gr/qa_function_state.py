#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# state= of the function blocks: a state of its own for every block
# made from a function, kept between the calls of the function.

import dataclasses
import functools
import warnings

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

F32 = np.float32
I32 = np.int32


class source(gr.sync_block):
    """Outputs the given items once, at most chunk items per call."""

    def __init__(self, data, item=F32, chunk=None):
        gr.sync_block.__init__(self, 'source', in_sig=None, out_sig=[item])
        self.data = np.asarray(data, dtype=np.dtype(item).base)
        self.chunk = chunk
        self.sent = 0

    def work(self, input_items, output_items):
        if self.sent == len(self.data):
            return -1
        n = min(len(output_items[0]), len(self.data) - self.sent, self.chunk or len(self.data))
        output_items[0][:n] = self.data[self.sent:self.sent + n]
        self.sent += n
        return n


class sink(gr.sync_block):
    """Keeps the items it is given."""

    def __init__(self, item=F32):
        gr.sync_block.__init__(self, 'sink', in_sig=[item], out_sig=None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


@gr.sync_function(state=lambda: {"last": 0.0, "calls": 0})
def differ(x: F32, *, state) -> F32:
    """The difference of each item to the one before it."""
    y = np.diff(x, prepend=state["last"])
    state["last"] = x[-1]
    state["calls"] += 1
    return y


def ramp(n, first=1):
    return np.arange(first, first + n, dtype=F32)


def pieces(blk, n):
    """The block, set to make at most n output items per call, so that a test needs many calls."""
    blk.set_max_noutput_items(n)
    return blk


class test_function_state(gr_unittest.TestCase):

    # What the state is and who owns it

    def test_state_is_kept_between_calls(self):
        # In pieces of 3 items: a block without state would output the
        # first item of every piece instead of a difference
        tb = gr.top_block()
        data = np.cumsum(ramp(30))
        src, blk, snk = source(data), pieces(differ(), 3), sink()
        tb.connect(src, blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), ramp(30).tolist())
        self.assertGreaterEqual(blk.state["calls"], 10)
        self.assertEqual(blk.state["last"], data[-1])

    def test_every_block_has_its_own_state(self):
        a, b = differ(), differ()
        self.assertIsNot(a.state, b.state)
        self.assertEqual(a.state, {"last": 0.0, "calls": 0})
        gr_unittest.run_block(a, ramp(5))
        self.assertEqual(a.state["last"], 5.0)
        self.assertEqual(b.state, {"last": 0.0, "calls": 0})
        self.assertEqual(gr_unittest.run_block(b, ramp(5)).tolist(), [1.0] * 5)

    def test_two_blocks_in_one_flowgraph(self):
        tb = gr.top_block()
        src_a, src_b = source(np.cumsum(ramp(200)), chunk=7), source(100 * ramp(200), chunk=5)
        a, b = pieces(differ(), 7), pieces(differ(), 5)
        snk_a, snk_b = sink(), sink()
        tb.connect(src_a, a, snk_a)
        tb.connect(src_b, b, snk_b)
        tb.run()
        self.assertEqual(snk_a.data().tolist(), ramp(200).tolist())
        self.assertEqual(snk_b.data().tolist(), [100.0] * 200)
        self.assertEqual((a.state["last"], b.state["last"]), (20100.0, 20000.0))

    def test_factory_is_called_once_per_block(self):
        made = []

        def make():
            made.append(len(made))
            return {"n": 0}

        @gr.sync_function(state=make)
        def count(x: F32, *, state) -> F32:
            state["n"] += len(x)
            return x

        self.assertEqual(made, [])
        blocks = [count(), count(), count()]
        self.assertEqual(made, [0, 1, 2])
        gr_unittest.run_block(blocks[0], ramp(100))
        gr_unittest.run_block(blocks[0], ramp(100))
        self.assertEqual(made, [0, 1, 2])
        self.assertEqual([blk.state["n"] for blk in blocks], [200, 0, 0])

    def test_state_from_outside(self):
        blk = differ()
        blk.state["last"] = 10.0
        self.assertEqual(gr_unittest.run_block(blk, ramp(3, 11)).tolist(), [1.0, 1.0, 1.0])
        blk.state = {"last": 100.0, "calls": 0}
        self.assertEqual(gr_unittest.run_block(blk, ramp(3, 101)).tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(blk.state["last"], 103.0)

    def test_a_second_run_goes_on_with_the_state(self):
        blk = differ()
        self.assertEqual(gr_unittest.run_block(blk, ramp(4)).tolist(), [1.0] * 4)
        # no reset when the flowgraph starts: 5 follows 4
        self.assertEqual(gr_unittest.run_block(blk, ramp(4, 5)).tolist(), [1.0] * 4)

        tb = gr.top_block()
        src, snk = source(ramp(4, 9)), sink()
        tb.connect(src, blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), [1.0] * 4)
        src.sent = 0
        tb.run()
        self.assertEqual(snk.data().tolist(), [1.0] * 4 + [-3.0, 1.0, 1.0, 1.0])

    def test_reset_state(self):
        blk = differ()
        gr_unittest.run_block(blk, ramp(4))
        old = blk.state
        new = blk.reset_state()
        self.assertIs(new, blk.state)
        self.assertIsNot(new, old)
        self.assertEqual(new, {"last": 0.0, "calls": 0})
        self.assertEqual(old["last"], 4.0)
        self.assertEqual(gr_unittest.run_block(blk, ramp(4, 5)).tolist(), [5.0, 1.0, 1.0, 1.0])
        self.assertTrue(differ.reset_state.__doc__.strip())

    def test_function_attribute_and_names(self):
        self.assertEqual(differ.__name__, 'differ')
        self.assertEqual(differ.__doc__, "The difference of each item to the one before it.")
        state = {"last": 2.0, "calls": 0}
        self.assertEqual(differ.function(ramp(3, 3), state=state).tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(state, {"last": 5.0, "calls": 1})
        blk = differ(name="d")
        self.assertEqual((blk.name(), blk.input_names()), ("d", ('x',)))
        self.assertEqual([p.dtype for p in blk.inputs + blk.outputs], [np.dtype(F32)] * 2)
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'state'"):
            differ(state={})

    # What may make the state

    def test_state_from_parameters(self):
        @gr.sync_function(state=lambda taps: np.zeros(len(taps) - 1, dtype=F32))
        def fir(x: F32, *, taps=(1.0,), state) -> F32:
            padded = np.concatenate((state, x))
            state[:] = padded[len(padded) - len(state):]
            return np.convolve(padded, taps, mode='valid')

        taps = (0.5, 0.25, 0.125, 0.0625)
        blk = pieces(fir(taps=taps), 5)
        self.assertEqual(blk.state.shape, (3,))
        self.assertEqual(fir().state.shape, (0,))
        data = np.cos(ramp(64))
        tb = gr.top_block()
        src, snk = source(data, chunk=5), sink()
        tb.connect(src, blk, snk)
        tb.run()
        np.testing.assert_allclose(snk.data(), np.convolve(data, taps)[:64], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(blk.state, data[-3:])

    def test_factory_parameters_with_defaults_and_several(self):
        seen = []

        def make(gain, offset, scale=3, *args, **kwargs):
            seen.append((gain, offset, scale, args, kwargs))
            return [gain, offset]

        @gr.sync_function(state=make)
        def f(x: F32, *, offset=1, gain=2.0, unused=None, state) -> F32:
            return x

        self.assertEqual(f(gain=5.0).state, [5.0, 1])
        self.assertEqual(seen, [(5.0, 1, 3, (), {})])

    def test_reset_state_uses_the_present_parameters(self):
        @gr.sync_function(state=lambda size: np.zeros(size))
        def f(x: F32, *, size=2, state) -> F32:
            return x

        blk = f(size=3)
        blk.size = 5
        self.assertEqual(blk.state.shape, (3,))
        self.assertEqual(blk.reset_state().shape, (5,))

    def test_classes_as_factory(self):
        @dataclasses.dataclass
        class average:
            total: float = 0.0
            count: int = 0

        @dataclasses.dataclass
        class scaled:
            gain: float
            total: float = 0.0

        @gr.sink_function(state=average)
        def mean(x: F32, *, state):
            state.total += float(x.sum())
            state.count += len(x)

        blk = mean()
        gr_unittest.run_block(blk, ramp(4))
        self.assertEqual(blk.state, average(10.0, 4))
        self.assertEqual(mean().state, average())

        @gr.sink_function(state=scaled)
        def weighted(x: F32, *, gain=2.0, state):
            state.total += state.gain * float(x.sum())

        blk = weighted(gain=3.0)
        gr_unittest.run_block(blk, ramp(4))
        self.assertEqual(blk.state, scaled(3.0, 30.0))

        for factory, empty in ((dict, {}), (list, []), (bytearray, bytearray()),
                               (functools.partial(np.zeros, 3), None)):
            @gr.sync_function(state=factory)
            def f(x: F32, *, state) -> F32:
                return x

            a, b = f(), f()
            self.assertIsNot(a.state, b.state)
            if empty is not None:
                self.assertEqual(a.state, empty)
            else:
                self.assertEqual(a.state.tolist(), [0.0, 0.0, 0.0])

    def test_annotated_state_parameter(self):
        @gr.sync_function(state=dict)
        def f(x: F32, *, state: dict) -> F32:
            state["n"] = state.get("n", 0) + len(x)
            return x

        blk = f()
        self.assertEqual(len(blk.outputs), 1)
        gr_unittest.run_block(blk, ramp(4))
        self.assertEqual(blk.state, {"n": 4})

    def test_error_in_the_factory(self):
        @gr.sync_function(state=lambda n: [1 / n])
        def f(x: F32, *, n=1, state) -> F32:
            return x

        self.assertEqual(f().state, [1.0])
        with self.assertRaises(ZeroDivisionError):
            f(n=0)

    def test_state_that_cannot_change_is_refused(self):
        for value in (None, 0.0, 0, True, 1j, "text", b"bytes", np.float32(0)):
            @gr.sync_function(state=lambda: value)
            def f(x: F32, *, state) -> F32:
                return x

            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, r"^f\(\): the function given as state= returned .*cannot be "
                                                       "changed in place.*a dict, a list, a numpy array"):
                    f()

    # The other kinds of function blocks

    def test_source_with_a_counter(self):
        @gr.source_function(state=lambda first: {"next": first})
        def counter(n, *, first=0, state) -> I32:
            value = state["next"]
            state["next"] += n
            return np.arange(value, value + n, dtype=I32)

        blk = counter()
        self.assertEqual(gr_unittest.run_block(blk, max_items=1000).tolist(), list(range(1000)))
        self.assertGreaterEqual(blk.state["next"], 1000)
        self.assertEqual(gr_unittest.run_block(counter(first=5), max_items=4).tolist(), [5, 6, 7, 8])
        self.assertEqual(counter().state, {"next": 0})

    def test_source_that_fills_its_buffer_and_ends(self):
        @gr.source_function(state=lambda: [0])
        def limited(*, out: I32, limit=10, state):
            n = min(len(out), limit - state[0])
            if n == 0:
                return gr.WORK_DONE
            out[:n] = np.arange(state[0], state[0] + n)
            state[0] += n
            return n

        tb = gr.top_block()
        blk, snk = pieces(limited(limit=25), 4), sink(I32)
        self.assertEqual(blk.output_names(), ('out',))
        tb.connect(blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), list(range(25)))
        self.assertEqual(blk.state, [25])

    def test_sink(self):
        @gr.sink_function(state=list)
        def keep(x: F32, *, state):
            state.extend(x.tolist())

        a, b = keep(), keep()
        gr_unittest.run_block(a, ramp(5))
        self.assertEqual(a.state, ramp(5).tolist())
        self.assertEqual(b.state, [])

    def test_decimator(self):
        @gr.decim_function(decim=4, state=lambda: {"sum": 0.0})
        def running(x: F32, *, state) -> F32:
            sums = state["sum"] + np.cumsum(x.reshape(-1, 4).sum(axis=1))
            state["sum"] = float(sums[-1])
            return sums

        tb = gr.top_block()
        src, blk, snk = source(ramp(80), chunk=8), pieces(running(), 3), sink()
        tb.connect(src, blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), np.cumsum(ramp(80).reshape(-1, 4).sum(axis=1)).tolist())

    def test_interpolator(self):
        @gr.interp_function(interp=2, state=lambda: {"last": 0.0})
        def halfway(x: F32, *, state) -> F32:
            before = np.concatenate(([state["last"]], x[:-1]))
            state["last"] = x[-1]
            return np.stack(((before + x) / 2, x), axis=1).ravel()

        tb = gr.top_block()
        src, blk, snk = source(2 * ramp(40), chunk=3), pieces(halfway(), 6), sink()
        tb.connect(src, blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), ramp(80).tolist())

    def test_message_function(self):
        @gr.message_function("in", "out", state=lambda first: {"count": first})
        def number(msg, *, first=0, state):
            state["count"] += 1
            return pmt.cons(pmt.from_long(state["count"]), msg)

        a, b = number(), number(first=10)
        messages = [pmt.intern("a"), pmt.intern("b"), pmt.intern("c")]
        result = gr_unittest.run_block(a, messages={"in": messages})
        self.assertEqual([pmt.to_python(m) for m in result.messages["out"]], [(1, 'a'), (2, 'b'), (3, 'c')])
        self.assertEqual((a.state, b.state), ({"count": 3}, {"count": 10}))
        result = gr_unittest.run_block(b, messages={"in": messages[:1]})
        self.assertEqual([pmt.to_python(m) for m in result.messages["out"]], [(11, 'a')])
        self.assertEqual(a.reset_state(), {"count": 0})

    def test_message_function_without_output(self):
        @gr.message_function("in", state=list)
        def keep(msg, *, state):
            state.append(pmt.to_python(msg))

        blk = keep()
        gr_unittest.run_block(blk, messages={"in": [1, 2, 3]})
        self.assertEqual(blk.state, [1, 2, 3])

    # With the other options

    def test_per_item_gets_the_state_on_every_call(self):
        @gr.sync_function(per_item=True, state=lambda: {"last": 0.0, "calls": 0})
        def one(x: F32, *, state) -> F32:
            y = x - state["last"]
            state["last"] = x
            state["calls"] += 1
            return y

        blk = one()
        self.assertEqual(gr_unittest.run_block(blk, np.cumsum(ramp(20))).tolist(), ramp(20).tolist())
        self.assertEqual(blk.state["calls"], 20)

    def test_per_item_vectors(self):
        @gr.sync_function(per_item=True, state=lambda n: np.zeros(n, dtype=F32))
        def peak_hold(x: gr.vector(F32, "n"), *, n=4, state) -> gr.vector(F32, "n"):
            np.maximum(state, x, out=state)
            return state

        blk = peak_hold(n=3)
        data = np.array([[1, 5, 2], [3, 1, 1], [0, 9, 4]], dtype=F32)
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(out.tolist(), [[1, 5, 2], [3, 5, 2], [3, 9, 4]])
        self.assertEqual(blk.state.tolist(), [3, 9, 4])
        self.assertEqual(peak_hold().state.shape, (4,))
        self.assertIsInstance(blk, peak_hold)

    def test_window(self):
        @gr.sync_function(window=3, state=lambda: {"frames": 0, "calls": 0})
        def moving(x: F32, *, state) -> F32:
            state["frames"] += len(x)
            state["calls"] += 1
            return x.sum(axis=1)

        blk = moving()
        out = gr_unittest.run_block(blk, ramp(50))
        self.assertEqual(out.tolist(), np.convolve(ramp(50), np.ones(3))[:50].tolist())
        self.assertEqual(blk.state["frames"], 50)
        self.assertLess(blk.state["calls"], 50)

    def test_window_from_a_parameter(self):
        @gr.sink_function(window="size", hop="size", state=lambda size: {"size": size, "frames": []})
        def frames(x: F32, *, size=4, state):
            state["frames"].extend(x.tolist())

        blk = frames(size=2)
        gr_unittest.run_block(blk, ramp(6))
        self.assertEqual(blk.state, {"size": 2, "frames": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]})

    def test_in_place_outputs(self):
        @gr.sync_function(state=lambda: {"total": 0.0})
        def accumulate(x: F32, *, out: F32, gain=1.0, state):
            out[:] = state["total"] + gain * np.cumsum(x)
            state["total"] = float(out[-1])

        tb = gr.top_block()
        src, blk, snk = source(ramp(30), chunk=4), pieces(accumulate(gain=2.0), 4), sink()
        tb.connect(src, blk, snk)
        tb.run()
        self.assertEqual(snk.data().tolist(), (2 * np.cumsum(ramp(30))).tolist())
        self.assertEqual(blk.output_names(), ('out',))

    def test_explicit_signature(self):
        @gr.sync_function(in_sig=[F32], out_sig=[F32, I32], state=lambda: [0])
        def numbered(x, *, state):
            first = state[0]
            state[0] += len(x)
            return x, np.arange(first, first + len(x))

        tb = gr.top_block()
        src, blk, snk_x, snk_n = source(ramp(30), chunk=4), pieces(numbered(), 4), sink(), sink(I32)
        tb.connect(src, blk, snk_x)
        tb.connect((blk, 1), snk_n)
        tb.run()
        self.assertEqual(snk_n.data().tolist(), list(range(30)))

    def test_batched_is_refused(self):
        for decorator, name, options in ((gr.sync_function, 'gr.sync_function', {}),
                                         (gr.decim_function, 'gr.decim_function', {'decim': 2}),
                                         (gr.interp_function, 'gr.interp_function', {'interp': 2})):
            with self.subTest(decorator=name):
                with self.assertRaisesRegex(TypeError, "^" + name + ": batched=True cannot be combined with "
                                                       "state=.*called a second time.*Leave batched out"):
                    @decorator(batched=True, state=dict, **options)
                    def f(x: F32, *, state) -> F32:
                        return x

    # Mistakes when the function is decorated

    def test_state_must_be_callable(self):
        for value in ({"last": 0.0}, [0], 0.0, None, np.zeros(3), "state"):
            for decorator, name in ((gr.sync_function, 'gr.sync_function'), (gr.source_function,
                                                                             'gr.source_function'),
                                    (gr.sink_function, 'gr.sink_function')):
                with self.subTest(value=value, decorator=name):
                    with self.assertRaisesRegex(TypeError, "^" + name + ": state must be a function.*"
                                                           "state=lambda: {'last': 0.0}.*shared"):
                        decorator(state=value)(lambda x: x)
        with self.assertRaisesRegex(TypeError, "^gr.decim_function: state must be a function"):
            gr.decim_function(decim=2, state={})(lambda x: x)
        with self.assertRaisesRegex(TypeError, "^gr.interp_function: state must be a function"):
            gr.interp_function(interp=2, state={})(lambda x: x)
        with self.assertRaisesRegex(TypeError, "^gr.message_function: state must be a function"):
            gr.message_function("in", state={})

    def test_function_without_state_parameter(self):
        with self.assertRaisesRegex(TypeError, r"^gr.sync_function: .*f\(\): with state= the function gets the "
                                               r"state.*does not have. Add it, as in def f\(x, \*, state\)"):
            @gr.sync_function(state=dict)
            def f(x: F32) -> F32:
                return x

        with self.assertRaisesRegex(TypeError, r"^gr.message_function: .*as in def g\(msg, \*, state\)"):
            @gr.message_function("in", state=dict)
            def g(msg):
                return None

    def test_state_as_a_port_is_refused(self):
        with self.assertRaisesRegex(TypeError, "^gr.sync_function: .*'state' is a positional parameter here, "
                                               r"that is an input port.*def f\(x, \*, state\)"):
            @gr.sync_function(state=dict)
            def f(state: F32) -> F32:
                return state

    def test_state_as_a_block_parameter_is_refused(self):
        with self.assertRaisesRegex(TypeError, "^gr.sync_function: .*'state=None' has a default value here.*"
                                               "parameter of the block of the same name"):
            @gr.sync_function(state=dict)
            def f(x: F32, *, state=None) -> F32:
                return x

        with self.assertRaisesRegex(TypeError, "the parameter 'reset_state' cannot be a parameter of the block"):
            @gr.sync_function(state=dict)
            def g(x: F32, *, reset_state=False, state) -> F32:
                return x

    def test_factory_parameter_that_is_no_block_parameter(self):
        with self.assertRaisesRegex(TypeError, r"^gr.sync_function: .*f\(\): the function given as state= .*its "
                                               r"parameter 'taps' is not a parameter of the block: .*f\(\) has "
                                               r"the parameter 'gain'.*def f\(\.\.\., \*, taps=1, state\)"):
            @gr.sync_function(state=lambda taps: [taps])
            def f(x: F32, *, gain=1.0, state) -> F32:
                return x

        with self.assertRaisesRegex(TypeError, r"is not a parameter of the block: .*g\(\) has none"):
            @gr.source_function(state=lambda n: [n])
            def g(n, *, state) -> F32:
                return np.zeros(n, dtype=F32)

    # What is as it was

    def test_without_state_nothing_changes(self):
        with self.assertRaisesRegex(TypeError, "keyword-only parameter 'state' has neither a default value nor "
                                               "an annotation"):
            @gr.sync_function
            def f(x: F32, *, state) -> F32:
                return x

        # a parameter of the block called state, set by who makes the block
        @gr.sync_function
        def g(x: F32, *, state=None) -> F32:
            state["n"] += len(x)
            return x

        blk = g(state={"n": 0})
        gr_unittest.run_block(blk, ramp(4))
        self.assertEqual(blk.state, {"n": 4})
        self.assertFalse(hasattr(blk, 'reset_state'))

        # an output buffer called state
        @gr.sync_function
        def h(x: F32, *, state: F32):
            state[:] = x

        self.assertEqual(h().output_names(), ('state',))
        self.assertEqual(gr_unittest.run_block(h(), ramp(4)).tolist(), ramp(4).tolist())

    def test_stateful_callables_are_still_refused(self):
        class callable_object:
            def __call__(self, x: F32) -> F32:
                return x

        for thing in (callable_object(), functools.partial(lambda x, k: x, k=1), callable_object().__call__):
            with self.assertRaisesRegex(TypeError, "must decorate a function"):
                gr.sync_function(thing)

    def test_no_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            blk = differ()
            gr_unittest.run_block(blk, ramp(100))
            blk.reset_state()
        self.assertEqual(caught, [])


if __name__ == '__main__':
    gr_unittest.run(test_function_state)
