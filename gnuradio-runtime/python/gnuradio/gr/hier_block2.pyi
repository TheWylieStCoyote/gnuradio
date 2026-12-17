#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Type stubs for gnuradio.gr.hier_block2.

A hier_block2 copies the public methods of its C++ hier_block2_pb onto
itself when it is made (_forward_impl_members). The stub says so by
deriving from the classes that hold those methods in gr_python.pyi.
"""

from typing import Any, Protocol, Union, overload

import pmt

from .gr_python import _basic_block_api, _hier_block2_api, basic_block, hier_block2_pb, io_signature
from .gr_python import logger as _logger

# What can be connected: C++ blocks, Python blocks and hierarchical blocks
class _Connectable(Protocol):
    def to_basic_block(self) -> basic_block: ...

# A block stands for its port 0; (block, port) names another port. Any
# indexable pair is taken at run time, so lists are let through unchecked.
_Endpoint = Union[_Connectable, tuple[_Connectable, int], list[Any]]

class hier_block2(_hier_block2_api, _basic_block_api):
    _impl: hier_block2_pb
    logger: _logger
    def __init__(
        self,
        name: str,
        input_signature: io_signature,
        output_signature: io_signature,
        underlying_impl: hier_block2_pb | None = None,
    ) -> None: ...
    def connect(self, *points: _Endpoint) -> None: ...
    def disconnect(self, *points: _Endpoint) -> None: ...

    # Both ports are given the same way, as str or as PMT. With two
    # arguments, each is a (block, port) pair.
    @overload
    def msg_connect(self, src: _Connectable, srcport: str, dst: _Connectable, dstport: str) -> None: ...
    @overload
    def msg_connect(
        self, src: _Connectable, srcport: pmt.pmt_base, dst: _Connectable, dstport: pmt.pmt_base
    ) -> None: ...
    @overload
    def msg_connect(self, src: tuple[_Connectable, str], srcport: tuple[_Connectable, str]) -> None: ...
    @overload
    def msg_connect(
        self, src: tuple[_Connectable, pmt.pmt_base], srcport: tuple[_Connectable, pmt.pmt_base]
    ) -> None: ...
    @overload
    def msg_disconnect(self, src: _Connectable, srcport: str, dst: _Connectable, dstport: str) -> None: ...
    @overload
    def msg_disconnect(
        self, src: _Connectable, srcport: pmt.pmt_base, dst: _Connectable, dstport: pmt.pmt_base
    ) -> None: ...
    @overload
    def msg_disconnect(self, src: tuple[_Connectable, str], srcport: tuple[_Connectable, str]) -> None: ...
    @overload
    def msg_disconnect(
        self, src: tuple[_Connectable, pmt.pmt_base], srcport: tuple[_Connectable, pmt.pmt_base]
    ) -> None: ...
    def message_port_register_hier_in(self, portname: str) -> None: ...
    def message_port_register_hier_out(self, portname: str) -> None: ...
