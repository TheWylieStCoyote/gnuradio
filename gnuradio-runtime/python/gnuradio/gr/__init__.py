#
# Copyright 2003-2012, 2018 Free Software Foundation, Inc.
# Copyright 2021 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# The presence of this file turns this directory into a Python package

"""
Core contents.
"""

# This is the main GNU Radio python module.
# We pull the pybind output and the other modules into the gnuradio.gr namespace

# If gnuradio is installed then the pybind output will be in this directory.
# Otherwise it will reside in bindings/.

import os

try:
    from .gr_python import *
except ImportError:
    dirname, filename = os.path.split(os.path.abspath(__file__))
    __path__.append(os.path.join(dirname, "bindings"))
    from .gr_python import *

from .exceptions import *
from .top_block import *
from .hier_block2 import *
from .tag_utils import *
from . import block_methods
from .connect_syntax import block_port, port_chain
from .gateway import basic_block, sync_block, decim_block, interp_block, msg_block, py_io_signature, BlockDefinitionWarning, vector, ports
from .gateway import msg_handler, pdu_handler
from .gateway import stream_port, stream_ports, stream_port_of, PortTypeWarning
from .gateway import tagged_stream_block
from .adapters import to_vector, to_stream
from .function_blocks import (sync_function, decim_function, interp_function, source_function,
                              sink_function, message_function)
from ._version import *
from ._timer import *
from ._logging_handler import *
from ._deprecation import *

log = gr.logger("log")
log.set_level(prefs().get_string("LOG", "log_level", "notset"))
log_debug = gr.logger("log_debug")

io_signaturev = io_signature.makev
io_signature3 = io_signature.make3
io_signature2 = io_signature.make2
