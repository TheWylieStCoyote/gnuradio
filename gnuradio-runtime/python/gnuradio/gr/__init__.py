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

This is the GNU Radio runtime: flowgraphs (top_block, hier_block2), the
base classes for blocks written in Python (sync_block, decim_block,
interp_block, basic_block, msg_block, tagged_stream_block) and the
decorators that make a block from a function (sync_function and its
relatives), stream tags (tag_t, tag_to_python,
python_to_tag), I/O signatures, logging and preferences. The signal
processing blocks are in the other gnuradio modules, such as
gnuradio.blocks.

A flowgraph is a top_block with connected blocks in it. This one has two
blocks, both written here in Python: a source, which ends the flowgraph by
returning -1 from work() when its data is used up, and a sink.

    >>> import numpy
    >>> from gnuradio import gr
    >>> class source(gr.sync_block):
    ...     def __init__(self, data):
    ...         gr.sync_block.__init__(self, "source", None, [numpy.float32])
    ...         self.data = list(data)
    ...     def work(self, input_items, output_items):
    ...         n = min(len(self.data), len(output_items[0]))
    ...         output_items[0][:n] = self.data[:n]
    ...         del self.data[:n]
    ...         return n or -1
    >>> class sink(gr.sync_block):
    ...     def __init__(self):
    ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
    ...         self.data = []
    ...     def work(self, input_items, output_items):
    ...         self.data.extend(input_items[0].tolist())
    ...         return len(input_items[0])
    >>> tb = gr.top_block("example")
    >>> src, snk = source([1, 2, 3]), sink()
    >>> tb.connect(src, snk)
    >>> tb.run()
    >>> snk.data
    [1.0, 2.0, 3.0]

See help(gr.top_block) for running flowgraphs, help(gr.hier_block2) for
connecting blocks and for blocks made of other blocks, help(gr.sync_block),
help(gr.decim_block), help(gr.interp_block) and help(gr.basic_block) for
writing blocks, and help(gr.tag_to_python) and help(gr.python_to_tag) for
stream tags.

Further help: gr.msg_block and gr.tagged_stream_block (blocks for messages
and for packets), gr.ports and gr.sync_function (ports from the signature
of a function), gr.vector, gr.matrix, gr.tensor, gr.stream_ports,
gr.to_vector and gr.to_stream (vector ports), gr.record (items with
named fields), gr.reshape, gr.flatten and
gr.transpose (the shape of the items in connect), gr.block_port and
gr.port_chain (block[port] and >> in connect), gr.chain (a hier block
from blocks in series), gr.msg_handler
and gr.pdu_handler (message handlers by decorator), gr.block_methods
(Python values where blocks took PMTs), gr.WorkTag (the tags of
self.tags() in work), gr.message_ports, gr.message_class, gr.PDU and
gr.Array (types for message ports, declared by the annotation of a
handler and by msg_outputs; a gr.MessageTypeError for a message of
another type), gr.MessageIn and gr.MessageOut (message ports as
attributes of the class, for msg_connect(a.out, b.input) and for type
checkers), gr.tag_key and gr.tag_keys (keys of stream tags that say
the type of the value), gr.declared_tags, gr.tag_info and gr.check_tags
(the tags a block declares with in_tags and out_tags), gr.timer,
gr.logging_handler, gr.deprecated, gr.version_info, and
gnuradio.gr_unittest.run_block for testing one block.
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
from . import tag_keys
from .tag_keys import tag_key, time_tag
from . import declared_tags
from .declared_tags import optional_tag, tag_info, check_tags
from . import block_methods
from .connect_syntax import block_port, port_chain
from .gateway import basic_block, sync_block, decim_block, interp_block, msg_block, py_io_signature, BlockDefinitionWarning, vector, ports
from .gateway import msg_handler, pdu_handler
from .gateway import matrix, tensor, record
from .gateway import stream_port, stream_ports, stream_port_of, PortTypeWarning
from .gateway import tagged_stream_block
from .adapters import to_vector, to_stream, reshape, flatten, transpose, moveaxis
from .function_blocks import (sync_function, decim_function, interp_function, source_function,
                              sink_function, message_function)
from ._version import *
from ._timer import *
from ._logging_handler import *
from ._deprecation import *
from ._msg_types import MessageTypeError, Array, PDU, message_port, message_ports, message_class
from ._port_attributes import MessageIn, MessageOut

log = gr.logger("log")
log.set_level(prefs().get_string("LOG", "log_level", "notset"))
log_debug = gr.logger("log_debug")

io_signaturev = io_signature.makev
io_signature3 = io_signature.make3
io_signature2 = io_signature.make2
