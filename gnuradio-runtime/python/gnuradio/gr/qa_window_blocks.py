#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr_unittest import run_block

F32 = np.float32
C64 = np.complex64

# (window, hop): overlap, no overlap, hop > window, window 1, hop not a
# divisor of the window, a window longer than a small chunk of work
PAIRS = [(1, 1), (3, 1), (64, 16), (10, 3), (4, 4), (3, 7), (1, 5), (100, 99), (7, 100), (300, 1), (9, 8)]


def frames_of(x, window, hop, skip_startup=False):
    """
    What the decorator promises, in plain numpy: frame j ends with item
    (j + 1) * hop - 1 of x, after window - hop zeros before the start.
    """
    overlap = max(window - hop, 0)
    padded = np.concatenate([np.zeros((overlap,) + x.shape[1:], x.dtype), x])
    count = len(x) // hop
    frames = np.zeros((count, window) + x.shape[1:], x.dtype)
    for j in range(count):
        frames[j] = padded[j * hop:j * hop + window]
    if skip_startup:
        frames = frames[-(-overlap // hop):]
    return frames


def measure(frames):
    """Something that depends on every item of a frame and on their order."""
    weights = np.arange(1, frames.shape[1] + 1, dtype=np.float64)
    return (frames.reshape(frames.shape[:2] + (-1,)).sum(axis=2) * weights).sum(axis=1)


def noise(n, dtype=F32, seed=1):
    return np.random.RandomState(seed).randint(-100, 100, n).astype(dtype)


def window_block(window, hop, **options):
    @gr.sync_function(window=window, hop=hop, **options)
    def measured(x: F32) -> np.float64:
        return measure(x)
    return measured


class frame_tags(gr.decim_block):
    """Records, for every frame, the item number that the docstring says it ends with."""

    def __init__(self):
        gr.decim_block.__init__(self)
        self.ends = []
        self.firsts = []

    @gr.ports(window=6, hop=2)
    def work(self, x: F32) -> F32:
        for j in range(len(x)):
            self.ends.append(self.nitems_read(0) + (j + 1) * 2 - 1)
            self.firsts.append(float(x[j, -1]))
        return x[:, -1]


class test_window_blocks(gr_unittest.TestCase):

    def test_function_block_matches_numpy(self):
        x = noise(5000)
        for window, hop in PAIRS:
            for skip in (False, True):
                with self.subTest(window=window, hop=hop, skip_startup=skip):
                    out = run_block(window_block(window, hop, skip_startup=skip)(), x)
                    np.testing.assert_array_equal(out, measure(frames_of(x, window, hop, skip)))

    def test_small_chunks(self):
        # Many calls of work, each for a few frames: frames that span the
        # boundary between two calls must come out the same.
        x = noise(20000, seed=2)
        for window, hop in PAIRS:
            for chunk in (1, 3, 64):
                for skip in (False, True):
                    with self.subTest(window=window, hop=hop, chunk=chunk, skip_startup=skip):
                        blk = window_block(window, hop, skip_startup=skip)()
                        blk.set_max_noutput_items(chunk)
                        data = x[:3000] if chunk == 1 else x
                        np.testing.assert_array_equal(
                            run_block(blk, data), measure(frames_of(data, window, hop, skip)))

    def test_calls_are_many_and_frames_are_views(self):
        seen = []

        @gr.sync_function(window=8, hop=2)
        def probe(x: F32) -> F32:
            seen.append((x.shape, x.flags.writeable, x.base is not None))
            return x[:, 0]

        blk = probe()
        blk.set_max_noutput_items(16)
        out = run_block(blk, noise(4000))
        self.assertEqual(len(out), 2000)
        self.assertGreater(len(seen), 100)
        for shape, writeable, is_view in seen:
            self.assertEqual(shape[1:], (8,))
            self.assertLessEqual(shape[0], 16)
            self.assertFalse(writeable)
            self.assertTrue(is_view)

    def test_frames_cannot_be_written(self):
        @gr.sync_function(window=4)
        def writes(x: F32) -> F32:
            x[0, 0] = 1
            return x[:, 0]

        with self.assertRaisesRegex(ValueError, "read-only"):
            run_block(writes(), noise(100))

    def test_hop_defaults_to_one(self):
        @gr.sync_function(window=5)
        def measured(x: F32) -> np.float64:
            return measure(x)

        x = noise(1000)
        blk = measured()
        self.assertEqual(blk.relative_rate(), 1.0)
        self.assertEqual(blk.history(), 5)
        np.testing.assert_array_equal(run_block(blk, x), measure(frames_of(x, 5, 1)))

    def test_rate_history_and_kind(self):
        for window, hop, history in ((64, 16, 49), (4, 4, 1), (3, 7, 1), (1, 1, 1), (10, 3, 8)):
            cls = window_block(window, hop)
            blk = cls()
            self.assertTrue(issubclass(cls, gr.decim_block))
            self.assertEqual(blk.history(), history)
            self.assertAlmostEqual(blk.relative_rate(), 1.0 / hop)
            info = cls.work.__gr_ports__
            self.assertEqual((info.window, info.hop, info.skip_startup), (window, hop, False))
        info = window_block(8, 2, skip_startup=True).work.__gr_ports__
        self.assertEqual((info.window, info.hop, info.skip_startup), (8, 2, True))
        self.assertIn('window 8 hop 2 skip startup', repr(info))

        @gr.sync_function
        def plain(x: F32) -> F32:
            return x
        info = plain.work.__gr_ports__
        self.assertEqual((info.window, info.hop, info.skip_startup), (None, None, False))
        self.assertTrue(repr(info).endswith('plain.work: in (x: float32) out (float32)>'))
        self.assertTrue(issubclass(plain, gr.sync_block))

    def test_startup_zeros_and_skip(self):
        x = np.arange(1, 21, dtype=F32)

        @gr.sync_function(window=4, hop=2, per_item=True)
        def first(x: F32) -> gr.vector(F32, 4):
            return x

        np.testing.assert_array_equal(run_block(first(), x)[:3], [[0, 0, 1, 2], [1, 2, 3, 4], [3, 4, 5, 6]])

        @gr.sync_function(window=4, hop=2, per_item=True, skip_startup=True)
        def clean(x: F32) -> gr.vector(F32, 4):
            return x

        out = run_block(clean(), x)
        np.testing.assert_array_equal(out[:2], [[1, 2, 3, 4], [3, 4, 5, 6]])
        self.assertEqual(len(out), 9)

        # hop does not divide the window: the first whole frame starts later
        @gr.sync_function(window=5, hop=3, per_item=True, skip_startup=True)
        def later(x: F32) -> gr.vector(F32, 5):
            return x

        np.testing.assert_array_equal(run_block(later(), x)[0], [2, 3, 4, 5, 6])

    def test_end_of_stream(self):
        # Only whole hops: 23 items, hop 5 -> 4 frames; a stream shorter
        # than the window gives nothing with skip_startup.
        self.assertEqual(len(run_block(window_block(8, 5)(), noise(23))), 4)
        self.assertEqual(len(run_block(window_block(8, 5, skip_startup=True)(), noise(23))), 3)
        self.assertEqual(len(run_block(window_block(3, 7)(), noise(20))), 2)
        self.assertEqual(len(run_block(window_block(16, 4, skip_startup=True)(), noise(11))), 0)

    def test_per_item_gets_one_frame(self):
        x = noise(3000)
        for window, hop in ((1, 1), (16, 4), (5, 3), (3, 7)):
            for skip in (False, True):
                shapes = set()

                @gr.sync_function(window=window, hop=hop, per_item=True, skip_startup=skip)
                def one(x: F32) -> np.float64:
                    shapes.add(x.shape)
                    return measure(x[None])[0]

                blk = one()
                blk.set_max_noutput_items(5)
                with self.subTest(window=window, hop=hop, skip_startup=skip):
                    np.testing.assert_array_equal(run_block(blk, x), measure(frames_of(x, window, hop, skip)))
                    self.assertEqual(shapes, {(window,)})

    def test_shaped_items(self):
        # (frames, window) + item shape
        x = noise(600 * 6).reshape(600, 2, 3)
        shapes = set()

        @gr.sync_function(window=5, hop=2)
        def shaped(x: gr.vector(F32, (2, 3))) -> np.float64:
            shapes.add(x.shape[1:])
            return measure(x)

        blk = shaped()
        blk.set_max_noutput_items(7)
        np.testing.assert_array_equal(run_block(blk, x), measure(frames_of(x, 5, 2)))
        self.assertEqual(shapes, {(5, 2, 3)})

        @gr.sync_function(window=5, hop=2, per_item=True)
        def newest(x: gr.vector(F32, (2, 3))) -> gr.vector(F32, (2, 3)):
            return x[-1]

        np.testing.assert_array_equal(run_block(newest(), x), x[1::2])

    def test_several_inputs_and_outputs(self):
        a, b = noise(2000, seed=3), noise(2000, C64, seed=4)

        class two(gr.decim_block):
            def __init__(self):
                gr.decim_block.__init__(self, "two")

            @gr.ports(window=6, hop=4)
            def work(self, a: F32, b: C64) -> gr.function_blocks._output_ports((np.float64, C64)):
                return measure(a), b.sum(axis=1)

        blk = two()
        blk.set_max_noutput_items(9)
        out_a, out_b = run_block(blk, [a, b])
        np.testing.assert_array_equal(out_a, measure(frames_of(a, 6, 4)))
        np.testing.assert_allclose(out_b, frames_of(b, 6, 4).sum(axis=1))

    def test_sink(self):
        got = []

        @gr.sink_function(window=4, hop=4)
        def collect(x: F32):
            got.append(x.copy())

        x = noise(1001)
        blk = collect()
        blk.set_max_noutput_items(3)
        self.assertIsNone(run_block(blk, x))
        np.testing.assert_array_equal(np.concatenate(got), x[:1000].reshape(250, 4))

        rows = []

        @gr.sink_function(window=3, hop=1, per_item=True, skip_startup=True)
        def each(x: F32):
            rows.append(x.copy())

        run_block(each(), x)
        np.testing.assert_array_equal(np.array(rows), frames_of(x, 3, 1, True))

    def test_parameters_and_fewer_items(self):
        @gr.sync_function(window=4, hop=2)
        def scaled(x: F32, *, gain=1.0) -> F32:
            # at most two frames per call: the others come again
            return gain * x[:2, -1]

        x = np.arange(200, dtype=F32)
        np.testing.assert_array_equal(run_block(scaled(gain=3.0), x), 3 * x[1::2])

    def test_work_done(self):
        @gr.sync_function(window=4, hop=2)
        def stops(x: F32) -> F32:
            return gr.WORK_DONE

        self.assertEqual(len(run_block(stops(), noise(100))), 0)

    def test_class_block_item_numbers(self):
        x = np.arange(500, dtype=F32)
        blk = frame_tags()
        blk.set_max_noutput_items(4)
        out = run_block(blk, x)
        np.testing.assert_array_equal(out, x[1::2])
        # the last item of every frame is the item the docstring names
        self.assertEqual([float(n) for n in blk.ends], blk.firsts)
        self.assertEqual(blk.history(), 5)
        self.assertEqual(blk.relative_rate(), 0.5)

    def test_tags_follow_the_rate(self):
        x = noise(400)
        tags = [(0, 'a', 1), (15, 'b', 2), (16, 'c', 3), (250, 'd', 4)]
        for skip in (False, True):
            result = run_block(window_block(64, 16, skip_startup=skip)(), x, in_tags=tags, tags=True)
            self.assertEqual(sorted((t.offset, str(t.key)) for t in result.tags),
                             [(0, 'a'), (1, 'b'), (1, 'c'), (16, 'd')])

    def test_class_block_decim_argument(self):
        class framed(gr.decim_block):
            def __init__(self, **kwargs):
                gr.decim_block.__init__(self, "framed", **kwargs)

            @gr.ports(window=8, hop=4)
            def work(self, x: F32) -> np.float64:
                return measure(x)

        x = noise(999)
        want = measure(frames_of(x, 8, 4))
        np.testing.assert_array_equal(run_block(framed(), x), want)
        np.testing.assert_array_equal(run_block(framed(decim=4), x), want)
        with self.assertRaisesRegex(ValueError, "decim=2 differs from hop=4"):
            framed(decim=2)

        blk = framed()
        blk.set_history(2)
        with self.assertRaisesRegex(ValueError, "do not call set_history"):
            run_block(blk, x)

    def test_refused(self):
        with self.assertRaisesRegex(TypeError, "is a gr.decim_block"):
            class on_sync(gr.sync_block):
                @gr.ports(window=4)
                def work(self, x: F32) -> F32:
                    return x[:, 0]
            on_sync()
        with self.assertRaisesRegex(TypeError, "not available for general_work"):
            class on_general(gr.basic_block):
                @gr.ports(window=4)
                def general_work(self, x: F32, *, out: F32):
                    return 0
        with self.assertRaisesRegex(TypeError, "needs the returning form"):
            class in_place(gr.decim_block):
                @gr.ports(window=4)
                def work(self, x: F32, *, out: F32):
                    return 0
        with self.assertRaisesRegex(TypeError, "needs at least one input port"):
            class source(gr.decim_block):
                @gr.ports(window=4)
                def work(self, n: int) -> F32:
                    return np.zeros(n, F32)
        with self.assertRaisesRegex(TypeError, "gr.sync_function: .* needs the returning form"):
            @gr.sync_function(window=4)
            def fills(x: F32, *, out: F32):
                return 0

    def test_argument_errors(self):
        for kwargs, error, text in (
                (dict(hop=2), TypeError, "hop is only understood together with window="),
                (dict(skip_startup=True), TypeError, "skip_startup is only understood together with window="),
                (dict(window=0), ValueError, "window must be an integer of at least 1, not 0"),
                (dict(window=4, hop=0), ValueError, "hop must be an integer of at least 1, not 0"),
                (dict(window=2.5), TypeError, "window must be an integer"),
                (dict(window=True), TypeError, "window must be an integer"),
                (dict(window=4, hop='2'), TypeError, "hop must be an integer"),
                (dict(window=4, skip_startup=1), TypeError, "skip_startup must be True or False")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(error, "gr.ports: " + text):
                    gr.ports(**kwargs)
                with self.assertRaisesRegex(error, "gr.sync_function: " + text):
                    @gr.sync_function(**kwargs)
                    def f(x: F32) -> F32:
                        return x
                with self.assertRaisesRegex(error, "gr.sink_function: " + text):
                    @gr.sink_function(**kwargs)
                    def g(x: F32):
                        pass
        # as before
        with self.assertRaisesRegex(TypeError, r"gr.ports: arguments \(frames\) are not supported yet"):
            gr.ports(frames=3)
        with self.assertRaises(TypeError):
            gr.decim_function(decim=2, window=4)
        with self.assertRaises(TypeError):
            gr.source_function(window=4)

    def test_documented(self):
        for doc in (gr.ports.__doc__, gr.sync_function.__doc__, gr.sink_function.__doc__,
                    gr.function_blocks.__doc__):
            self.assertIn('window', doc)
        for word in ('skip_startup', 'read-only', 'zeros', 'round(n / H)'):
            self.assertIn(word, gr.ports.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_window_blocks)
