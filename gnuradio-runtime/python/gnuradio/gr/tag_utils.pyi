#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Type stubs for gnuradio.gr.tag_utils.
"""

from typing import Any

from .gr_python import tag_t

class PythonTag:
    # None, None, None and False until tag_to_python() fills them in; key,
    # value and srcid are then what pmt.to_python() makes of the PMTs
    offset: int | None
    key: Any
    value: Any
    srcid: Any
    def __init__(self) -> None: ...

def tag_to_python(tag: tag_t) -> PythonTag: ...

# None when the argument is not a dict, list or tuple of the expected form
def python_to_tag(tag_struct: dict[str, Any] | list[Any] | tuple[Any, ...]) -> tag_t | None: ...
