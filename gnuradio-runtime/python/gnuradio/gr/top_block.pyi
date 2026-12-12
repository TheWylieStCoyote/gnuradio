#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Type stubs for gnuradio.gr.top_block.

A top_block is a hier_block2 around a C++ top_block_pb, whose methods it
copies onto itself in the same way.
"""

from .gr_python import _top_block_api, top_block_pb
from .hier_block2 import hier_block2

class top_block(hier_block2, _top_block_api):
    _impl: top_block_pb
    # Whether wait() and run() stop the flowgraph on Ctrl+C
    handle_sigint: bool
    def __init__(self, name: str = "top_block", catch_exceptions: bool = True) -> None: ...
    def start(self, max_noutput_items: int = 10000000) -> None: ...
    def stop(self) -> None: ...
    def run(self, max_noutput_items: int = 10000000) -> None: ...
    def unlock(self) -> None: ...
    def wait(self) -> None: ...
