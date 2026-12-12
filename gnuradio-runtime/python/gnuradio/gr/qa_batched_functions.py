#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import warnings

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr import function_blocks
from gnuradio.gr_unittest import run_block

F32 = np.float32
C64 = np.complex64
V4 = gr.vector(C64, 4)
M4 = gr.vector(C64, (4, 4))


def cplx(shape, seed=1):
    rs = np.random.RandomState(seed)
    return (rs.randn(*shape) + 1j * rs.randn(*shape)).astype(C64)


def real(shape, seed=1):
    return np.random.RandomState(seed).randn(*shape).astype(F32)


def state(blk):
    """None while the block still compares, True when it calls with batches, False for the loop."""
    return blk.__dict__.get('_gr_batched')


def run(blk, data, chunk=None):
    """Run the block; return its output and the warnings it gave."""
    if chunk is not None:
        blk.set_max_noutput_items(chunk)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_block(blk, data)
    return out, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def both(fn, in_sig, out_sig, decorator=gr.sync_function, **options):
    """The block classes for fn with per_item=True and with batched=True."""
    return (decorator(in_sig=in_sig, out_sig=out_sig, per_item=True, **options)(fn),
            decorator(in_sig=in_sig, out_sig=out_sig, batched=True, **options)(fn))


class test_batched_functions(gr_unittest.TestCase):

    def compare(self, fn, in_sig, out_sig, data, decorator=gr.sync_function, chunk=64, exact=False, **options):
        """A function that broadcasts: same output as the loop, no warning, and batches are used."""
        looped, batched = both(fn, in_sig, out_sig, decorator, **options)
        want, _ = run(looped(), data, chunk)
        blk = batched()
        got, warned = run(blk, data, chunk)
        self.assertEqual(warned, [])
        self.assertIs(state(blk), True)
        self.assertGreater(blk.__dict__['_gr_batched_calls'], 0)
        if exact:
            np.testing.assert_array_equal(got, want)
        else:
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
        return got

    def falls_back(self, fn, in_sig, out_sig, data, text, decorator=gr.sync_function, chunk=64, **options):
        """A function that does not: same output as the loop, one warning, and the loop is used."""
        looped, batched = both(fn, in_sig, out_sig, decorator, **options)
        want, _ = run(looped(), data, chunk)
        blk = batched()
        got, warned = run(blk, data, chunk)
        np.testing.assert_array_equal(got, want)
        self.assertIs(state(blk), False)
        self.assertEqual(len(warned), 1)
        self.assertIn("batched=True, but called with all items at once the function " + text, warned[0])
        self.assertIn("once per item from now on", warned[0])

    def test_matrix_functions(self):
        a = cplx((3000, 4, 4)) + 4 * np.eye(4, dtype=C64)
        b = cplx((3000, 4), seed=2)
        got = self.compare(lambda a, b: np.linalg.solve(a, b[..., None])[..., 0], [M4, V4], [V4], [a, b])
        np.testing.assert_allclose(got, np.linalg.solve(a, b[..., None])[..., 0], rtol=1e-3, atol=1e-3)
        self.compare(lambda a, b: a @ b, [M4, M4], [M4], [a, cplx((3000, 4, 4), seed=3)])
        self.compare(lambda a, b: np.einsum('...ij,...j->...i', a, b), [M4, V4], [V4], [a, b])
        self.compare(lambda a: np.linalg.inv(a), [M4], [M4], a)
        self.compare(lambda a: np.swapaxes(a, -1, -2).conj(), [M4], [M4], a, exact=True)

    def test_vector_and_stream_functions(self):
        x = cplx((2000, 64))
        self.compare(lambda x: np.abs(np.fft.fft(x)) ** 2, [gr.vector(C64, 64)], [gr.vector(F32, 64)], x)
        self.compare(lambda x: np.argmax(np.abs(x), axis=-1), [gr.vector(C64, 64)], [np.int32], x, exact=True)
        self.compare(lambda x: x[..., ::-1], [gr.vector(C64, 64)], [gr.vector(C64, 64)], x, exact=True)
        # a stream port: every item is a number
        self.compare(lambda x: 2 * x + 1, [F32], [F32], real((5000,)), exact=True)

    def test_several_outputs(self):
        x = cplx((1000, 8))
        looped, batched = both(lambda x: (np.abs(x), x.sum(axis=-1)), [gr.vector(C64, 8)],
                               [gr.vector(F32, 8), C64])
        blk = batched()
        (mags, sums), warned = run(blk, x, 16)
        self.assertEqual((state(blk), warned), (True, []))
        np.testing.assert_allclose(mags, np.abs(x), rtol=1e-5)
        np.testing.assert_allclose(sums, x.sum(axis=1), rtol=1e-4, atol=1e-4)

    def test_decimator_interpolator_window(self):
        x = real((6000,))
        got = self.compare(lambda x: x.sum(axis=-1), [F32], [F32], x, gr.decim_function, decim=4)
        np.testing.assert_allclose(got, x.reshape(-1, 4).sum(axis=1), rtol=1e-4, atol=1e-4)
        got = self.compare(lambda x: np.stack([x, -x], axis=-1), [F32], [F32], x, gr.interp_function, interp=2,
                           exact=True)
        np.testing.assert_array_equal(got, np.stack([x, -x], axis=1).ravel())
        got = self.compare(lambda x: x[..., -1] - x[..., 0], [F32], [F32], x, window=8, hop=2, exact=True)
        padded = np.concatenate([np.zeros(6, F32), x])
        np.testing.assert_array_equal(got, padded[7::2] - padded[:-7:2])
        self.compare(lambda x: x[..., -1] - x[..., 0], [F32], [F32], x, window=8, hop=2, skip_startup=True,
                     exact=True)
        # vectors through a decimator: (calls, decim, 4) in, (calls, 4) out
        v = real((3000, 4))
        self.compare(lambda x: x.max(axis=-2), [gr.vector(F32, 4)], [gr.vector(F32, 4)], v,
                     gr.decim_function, decim=3, exact=True)

    def test_parameters(self):
        @gr.sync_function(batched=True)
        def scaled(x: gr.vector(F32, "n"), *, n=4, gain=1.0) -> gr.vector(F32, "n"):
            return gain * x[..., ::-1]

        x = real((500, 6))
        blk = scaled(n=6, gain=3.0)
        got, warned = run(blk, x, 32)
        self.assertEqual(warned, [])
        self.assertIs(state(blk), True)
        np.testing.assert_array_equal(got, 3 * x[:, ::-1])

    def test_wrong_for_a_batch_values(self):
        vec = gr.vector(F32, 16)
        x = real((1500, 16))
        # same shape, other values: these are the dangerous ones
        self.falls_back(lambda x: x / np.abs(x).max(), [vec], [vec], x, "returned other values")
        self.falls_back(lambda x: x[::-1], [vec], [vec], x, "returned other values")
        self.falls_back(lambda x: x - x.mean(), [vec], [vec], x, "returned other values")
        self.falls_back(lambda x: np.cumsum(x, axis=0), [vec], [vec], x, "returned other values")
        self.falls_back(lambda x: np.sort(x, axis=0), [vec], [vec], x, "returned other values")

    def test_wrong_for_a_batch_shapes_and_errors(self):
        vec = gr.vector(F32, 16)
        x = real((1500, 16))
        self.falls_back(lambda x: np.sum(x), [vec], [F32], x, "returned an array of shape ()")
        self.falls_back(lambda x: np.argmax(x), [vec], [np.int64], x, "returned an array of shape ()")
        self.falls_back(lambda x: x[:4], [vec], [gr.vector(F32, 4)], x, "returned an array of shape")
        self.falls_back(lambda x: np.outer(x[:2], x[:2]), [vec], [gr.vector(F32, (2, 2))], x,
                        "returned an array of shape")

        def one_only(x):
            if x.ndim != 1:
                raise ValueError("one vector, please")
            return x

        self.falls_back(one_only, [vec], [vec], x, "raised ValueError: one vector, please")
        self.falls_back(lambda x: x.T, [M4], [M4], cplx((1500, 4, 4)), "returned")
        # a transpose of the wrong axes has the right shape when four items come at once
        self.falls_back(lambda x: x.T, [M4], [M4], cplx((1500, 4, 4)), "returned", chunk=4)

    def test_agreement_on_poor_data_proves_nothing(self):
        vec = gr.vector(F32, 8)

        @gr.sync_function(in_sig=[vec], out_sig=[vec], batched=True)
        def normalise(x):
            return x / np.abs(x).max()

        # one item per call: the batch is the item
        blk = normalise()
        x = real((40, 8))
        got, warned = run(blk, x, 1)
        self.assertEqual((state(blk), warned), (None, []))
        np.testing.assert_array_equal(got, x / np.abs(x).max(axis=1, keepdims=True))
        # all items equal: the wrong axis gives the same
        blk = normalise()
        same = np.tile(real((1, 8)), (300, 1))
        got, warned = run(blk, same, 16)
        self.assertEqual((state(blk), warned), (None, []))
        np.testing.assert_array_equal(got, same / np.abs(same).max(axis=1, keepdims=True))
        # equal items first, then others: caught when they come
        blk = normalise()
        mixed = np.concatenate([same, real((300, 8), seed=5)])
        got, warned = run(blk, mixed, 16)
        self.assertIs(state(blk), False)
        self.assertEqual(len(warned), 1)
        np.testing.assert_array_equal(got, mixed / np.abs(mixed).max(axis=1, keepdims=True))

    def test_later_check_of_one_item(self):
        vec = gr.vector(F32, 8)
        calls = []

        @gr.sync_function(in_sig=[vec], out_sig=[vec], batched=True)
        def turns_bad(x):
            # right at first; from the 100th call on wrong for a batch
            calls.append(x.ndim)
            if len(calls) > 100 and x.ndim == 2:
                return x[::-1]
            return x + 0

        blk = turns_bad()
        x = real((4000, 8))
        got, warned = run(blk, x, 8)
        self.assertIs(state(blk), False)
        self.assertEqual(len(warned), 1)
        self.assertIn("found later, in a check of one item", warned[0])
        self.assertEqual(len(got), len(x))
        # everything from the failed check on is right again
        every = function_blocks._BATCHED_CHECK_EVERY
        wrong = np.flatnonzero((got != x).any(axis=1))
        self.assertGreater(len(wrong), 0)
        self.assertLess(wrong.max() - wrong.min(), 8 * every)
        np.testing.assert_array_equal(got[wrong.max() + 1:], x[wrong.max() + 1:])

    def test_rounding_passes_and_nan(self):
        self.assertTrue(function_blocks._batched_matches(np.array([1.0, 2.0], F32),
                                                         np.array([1.0, 2.0], F32) * F32(1 + 1e-6)))
        self.assertFalse(function_blocks._batched_matches(np.array([1.0, 2.0], F32), np.array([1.0, 2.1], F32)))
        self.assertTrue(function_blocks._batched_matches(np.array([np.nan, np.inf, 1.0]),
                                                         np.array([np.nan, np.inf, 1.0])))
        self.assertFalse(function_blocks._batched_matches(np.array([np.nan, 1.0]), np.array([1.0, 1.0])))
        self.assertFalse(function_blocks._batched_matches(np.array([np.inf, 1.0]), np.array([-np.inf, 1.0])))
        self.assertFalse(function_blocks._batched_matches(np.array([1, 2]), np.array([1, 3])))
        self.assertFalse(function_blocks._batched_matches(np.zeros(3), np.zeros(4)))
        # small entries next to large ones may differ by the rounding of the large ones
        self.assertTrue(function_blocks._batched_matches(np.array([1e6, 1e-3], F32), np.array([1e6, 0.0], F32)))
        x = real((300, 8))
        x[::3] = 0

        def normalise(x):
            # 0 / 0 for every third item: nan in both
            with np.errstate(all='ignore'):
                return x / np.abs(x).max(axis=-1, keepdims=True)

        got = self.compare(normalise, [gr.vector(F32, 8)], [gr.vector(F32, 8)], x, chunk=16)
        self.assertTrue(np.isnan(got[::3]).all())

    def test_work_done(self):
        @gr.sync_function(in_sig=[F32], out_sig=[F32], batched=True)
        def until_negative(x):
            if np.ndim(x) == 0 and x < 0:
                return gr.WORK_DONE
            if np.ndim(x) and (x < 0).any():
                return gr.WORK_DONE
            return x

        x = np.arange(1, 2001, dtype=F32)
        x[1500] = -1
        blk = until_negative()
        got, warned = run(blk, x, 32)
        np.testing.assert_array_equal(got, x[:1500])
        self.assertEqual(warned, [])
        self.assertIs(state(blk), True)

    def test_warning_as_error(self):
        @gr.sync_function(in_sig=[gr.vector(F32, 8)], out_sig=[F32], batched=True)
        def total(x):
            return np.sum(x)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with self.assertRaisesRegex(RuntimeWarning, "total 'total': batched=True, but"):
                run_block(total(), real((100, 8)))

    def test_refused(self):
        with self.assertRaisesRegex(TypeError, "gr.sync_function: batched must be True or False, not 1"):
            @gr.sync_function(batched=1)
            def f(x: F32) -> F32:
                return x
        with self.assertRaisesRegex(TypeError, "batched=True needs an output port"):
            @gr.sync_function(batched=True)
            def g(x: F32):
                pass
        with self.assertRaisesRegex(TypeError, "gr.sync_function: .*batched=True needs the returning form"):
            @gr.sync_function(batched=True)
            def h(x: F32, *, out: F32):
                out[:] = x
        with self.assertRaises(TypeError):
            gr.sink_function(batched=True)
        with self.assertRaises(TypeError):
            gr.source_function(batched=True)

    def test_per_item_and_default_are_unchanged(self):
        vec = gr.vector(F32, 8)
        x = real((200, 8))
        shapes = set()

        @gr.sync_function(in_sig=[vec], out_sig=[vec], per_item=True)
        def one(x):
            shapes.add(x.shape)
            return x

        blk = one()
        np.testing.assert_array_equal(run_block(blk, x), x)
        self.assertEqual(shapes, {(8,)})
        self.assertNotIn('_gr_batched', blk.__dict__)

        @gr.sync_function(in_sig=[vec], out_sig=[vec])
        def whole(x):
            shapes.add(x.ndim)
            return x

        np.testing.assert_array_equal(run_block(whole(), x), x)
        self.assertEqual(shapes, {(8,), 2})

        # batched together with per_item=True is batched
        @gr.sync_function(in_sig=[vec], out_sig=[vec], per_item=True, batched=True)
        def either(x):
            return x + 0

        blk = either()
        run_block(blk, x)
        self.assertIs(state(blk), True)
        self.assertTrue(either.work.__gr_ports__.per_item)

    def test_documented(self):
        for doc in (gr.sync_function.__doc__, gr.decim_function.__doc__, gr.interp_function.__doc__,
                    function_blocks.__doc__):
            self.assertIn('batched', doc)
        for word in ('RuntimeWarning', 'side effects', '64th', 'promise'):
            self.assertIn(word, function_blocks.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_batched_functions)
