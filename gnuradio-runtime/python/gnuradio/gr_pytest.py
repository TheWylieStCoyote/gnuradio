#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
pytest fixtures for testing GNU Radio blocks.

Nothing else in GNU Radio imports this module or pytest. To use the
fixtures, name the module as a plugin in conftest.py:

    pytest_plugins = ["gnuradio.gr_pytest"]

and take them as test arguments:

    def test_scale(run_block):
        out = run_block(scale(2.0), numpy.array([1, 2, 3], dtype="f"))
        numpy.testing.assert_allclose(out, [2, 4, 6])

    def test_by_hand(tb):
        tb.connect(src, blk, snk)
        tb.run()
"""

import pytest

from gnuradio import gr, gr_unittest


@pytest.fixture
def tb():
    """A new gr.top_block, stopped and waited for after the test."""
    top = gr.top_block()
    yield top
    top.stop()
    top.wait()


@pytest.fixture
def run_block():
    """gr_unittest.run_block: run one block on data, return its output."""
    return gr_unittest.run_block
