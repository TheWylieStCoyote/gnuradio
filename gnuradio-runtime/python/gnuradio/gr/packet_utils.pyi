#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Type stubs for gnuradio.gr.packet_utils.
"""

from collections.abc import Iterable, Sequence
from typing import Any, TypeVar

from .gr_python import tag_t

_T = TypeVar("_T")

def make_lengthtags(
    lengths: Sequence[int], offsets: Sequence[int], tagname: str = "length", vlen: int = 1
) -> list[tag_t]: ...
def string_to_vector(string: Iterable[str]) -> list[int]: ...
def strings_to_vectors(strings: Iterable[Iterable[str]], tsb_tag_key: str) -> tuple[list[int], list[tag_t]]: ...
def vector_to_string(v: Iterable[int]) -> str: ...
def vectors_to_strings(data: Sequence[int], tags: Iterable[tag_t], tsb_tag_key: str) -> list[str]: ...
def count_bursts(data: Sequence[Any], tags: Iterable[tag_t], tsb_tag_key: str, vlen: int = 1) -> int: ...
def vectors_to_packets(
    data: Sequence[_T], tags: Iterable[tag_t], tsb_tag_key: str, vlen: int = 1
) -> list[Sequence[_T]]: ...
def packets_to_vectors(
    packets: Iterable[Sequence[_T]], tsb_tag_key: str, vlen: int = 1
) -> tuple[list[_T], list[tag_t]]: ...
