#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Type stubs for gnuradio.gr.gateway: blocks written in Python.

A gateway_block holds a C++ block_gateway in self.gateway and passes every
attribute it does not have itself on to it (__getattr__). The stub says so
by deriving from the classes that hold the methods of the C++ block in
gr_python.pyi; __getattr__ is left out on purpose, so that a misspelled
method name is an error.
"""

from collections.abc import Callable, Iterator, Sequence
from typing import Any, Union

import numpy
import numpy.typing

import pmt

from .gr_python import _basic_block_api, _block_api, _block_gateway_api, _Capsule
from .gr_python import basic_block as _basic_block
from .gr_python import block_gateway, gw_block_t, io_signature, work_return_t

_DType = numpy.dtype[Any]
_Array = numpy.ndarray[Any, numpy.dtype[Any]]
# Ports are given as a py_io_signature or as a sequence of numpy types, one
# for each port; None and () both mean no ports.
_IOSignature = Union[py_io_signature, Sequence[numpy.typing.DTypeLike], None]

def pointer_to_ndarray(addr: int, dtype: _DType, nitems: int) -> _Array: ...

class py_io_signature:
    def __init__(self, min_ports: int, max_ports: int, type_list: Sequence[numpy.typing.DTypeLike]) -> None: ...
    def gr_io_signature(self) -> io_signature: ...
    def port_types(self, nports: int) -> tuple[_DType, ...]: ...
    def __iter__(self) -> Iterator[_DType]: ...
    def __hash__(self) -> int: ...

class gateway_block(_block_gateway_api, _block_api, _basic_block_api):
    gateway: block_gateway
    msg_handlers: dict[pmt.pmt_base, Callable[[pmt.pmt_base], Any]]
    def __init__(self, name: str, in_sig: _IOSignature, out_sig: _IOSignature, block_type: gw_block_t) -> None: ...
    def to_basic_block(self) -> _basic_block: ...
    def fixed_rate_noutput_to_ninput(self, noutput_items: int) -> int: ...
    def in_sig(self) -> py_io_signature: ...
    def out_sig(self) -> py_io_signature: ...

    # The handler is looked up by its name when a message arrives: it has to
    # be a method of the block.
    def set_msg_handler(self, which_port: pmt.pmt_base, handler_function: Callable[[pmt.pmt_base], Any]) -> None: ...

    # To be defined in the block. The arrays are views of the buffers of the
    # ports. The result is the number of items produced on each output, or
    # -1 when the block is done; general_work() may also return gr.WORK_DONE
    # or gr.WORK_CALLED_PRODUCE, work() may not.
    def work(self, input_items: list[_Array], output_items: list[_Array]) -> int: ...
    def general_work(self, input_items: list[_Array], output_items: list[_Array]) -> int | work_return_t: ...
    def forecast(self, noutput_items: int, ninputs: int) -> list[int]: ...
    def start(self) -> bool: ...
    def stop(self) -> bool: ...

    # Called by the C++ block
    def handle_forecast(self, noutput_items: int, ninputs: int) -> list[int]: ...
    def handle_general_work(
        self, noutput_items: int, ninput_items: list[int], input_items: list[_Capsule], output_items: list[_Capsule]
    ) -> int: ...

class basic_block(gateway_block):
    def __init__(self, name: str, in_sig: _IOSignature, out_sig: _IOSignature) -> None: ...
    def consume_items(self, nitems: int) -> None: ...

class sync_block(gateway_block):
    def __init__(self, name: str, in_sig: _IOSignature, out_sig: _IOSignature) -> None: ...
    def consume_items(self, nitems: int) -> None: ...

class decim_block(gateway_block):
    def __init__(self, name: str, in_sig: _IOSignature, out_sig: _IOSignature, decim: int) -> None: ...
    def consume_items(self, nitems: int) -> None: ...

class interp_block(gateway_block):
    def __init__(self, name: str, in_sig: _IOSignature, out_sig: _IOSignature, interp: int) -> None: ...
    def consume_items(self, nitems: int) -> None: ...
