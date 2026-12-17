#
# Copyright 2006,2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import functools

from .gr_python import hier_block2_pb
from .gr_python import io_signature as _io_signature
from .gr_python import logger

import pmt


def _multiple_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, *points):
        if not points:
            raise ValueError("At least one block required for " + func.__name__)
        elif len(points) == 1:
            try:
                block = points[0].to_basic_block()
            except AttributeError:
                raise ValueError("At least two endpoints required for " + func.__name__)
            func(self, block)
        else:
            try:
                endp = [
                    (p.to_basic_block(), 0) if hasattr(p, "to_basic_block") else (p[0].to_basic_block(), p[1])
                    for p in points
                ]
            except (ValueError, TypeError, AttributeError) as err:
                raise ValueError("Unable to coerce endpoints: " + str(err))

            for (src, src_port), (dst, dst_port) in zip(endp, endp[1:]):
                func(self, src, src_port, dst, dst_port)

    return wrapped


def _optional_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, src, srcport, dst=None, dstport=None):
        if dst is None and dstport is None:
            try:
                (src, srcport), (dst, dstport) = src, srcport
            except (ValueError, TypeError) as err:
                raise ValueError("Unable to coerce endpoints: " + str(err))
        func(self, src.to_basic_block(), srcport, dst.to_basic_block(), dstport)

    return wrapped


# This makes a 'has-a' relationship to look like an 'is-a' one.
#
# It allows Python classes to subclass this one, while passing through
# method calls to the C++ class shared pointer from SWIG.
#
# It also allows us to intercept method calls if needed
#
class hier_block2(object):
    """
    Subclass this to create a python hierarchical block.

    This is a python wrapper around the C++ hierarchical block implementation.
    Provides convenience functions and allows proper Python subclassing.
    """

    def __init__(self, name: str, input_signature, output_signature, underlying_impl=None):
        """
        Create a hierarchical block with a given name and I/O signatures.

        Wrap the methods of the underlying C++ `hier_block_pb` in an impl
        object, and add the methods of that to this object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.
        """
        self._impl = underlying_impl or hier_block2_pb(name, input_signature, output_signature)
        self.logger = logger(f"Py Hier Blk {name}")
        self._forward_impl_members()

    def _forward_impl_members(self):
        """
        Make all public-facing function of the underlying hier block implementation available as members.

        Does not take the __getattr__ route, as that doesn't permit autocompletion to work.
        """
        for member in dir(self._impl):
            # can't necessarily use hasattr on an object that hasn't finished going through the __init__ chain
            if member.startswith("_") or member in dir(self):
                continue
            setattr(self, member, getattr(self._impl, member))

    def __repr__(self):
        """
        Return a representation of the block useful for debugging
        """
        return f"<python hier block {self.name()} wrapping GNU Radio hier_block2_pb object {id(self._impl):x}>"

    def __str__(self):
        """
        Return a string representation useful for human-aimed printing
        """
        return f"Python hierarchical block {self.name()}"

    # FIXME: these should really be implemented
    # in the original C++ class (gr_hier_block2), then they would all be inherited here

    @_multiple_endpoints
    def connect(self, *args):
        """
        Connect two or more block endpoints.  An endpoint is either a (block, port)
        tuple or a block instance.  In the latter case, the port number is assumed
        to be zero.

        To connect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If multiple arguments are provided, connect will attempt to wire them in series,
        interpreting the endpoints as inputs or outputs as appropriate.
        """
        self.primitive_connect(*args)

    @_multiple_endpoints
    def disconnect(self, *args):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.
        """
        self.primitive_disconnect(*args)

    @_optional_endpoints
    def msg_connect(self, *args):
        """
        Connect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)
        """
        self.primitive_msg_connect(*args)

    @_optional_endpoints
    def msg_disconnect(self, *args):
        """
        Disconnect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)
        """
        self.primitive_msg_disconnect(*args)

    def message_port_register_hier_in(self, portname):
        """
        Register a message port for this hier block
        """
        self.primitive_message_port_register_hier_in(pmt.intern(portname))

    def message_port_register_hier_out(self, portname):
        """
        Register a message port for this hier block
        """
        self.primitive_message_port_register_hier_out(pmt.intern(portname))

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph(self._impl)


def _chain_port_sizes(signature):
    """
    Return the item sizes of the ports that a chain exposes for one of its ends.

    The number of ports is min_streams() of the signature, but at least one if
    the signature allows any port at all (max_streams() is not zero).
    """
    nports = signature.min_streams()
    if nports < 1 and signature.max_streams() != 0:
        nports = 1
    return [signature.sizeof_stream_item(port) for port in range(nports)]


def _chain_io_signature(sizes):
    """
    Make an io_signature with exactly one port per entry of sizes.

    A non-empty list of sizes is required, even if there are no ports.
    """
    return _io_signature.makev(len(sizes), len(sizes), sizes or [0])


def chain(name, *blocks):
    """
    Make a hierarchical block from blocks connected in series.

    This replaces the hier_block2 subclass that is otherwise needed for the
    most common case, a few blocks one after the other:

        front_end = gr.chain("front_end", filt, demod)
        tb.connect(src, front_end, sink)

    Args:

    name (str): name of the hierarchical block.

    blocks: one or more blocks, in the order the samples pass through them.
    Anything that can be passed to connect() as a block works: C++ blocks,
    Python blocks, hierarchical blocks and other chains. (block, port) tuples
    are not accepted.

    Returns a gr.hier_block2. It holds references to the blocks, so the caller
    does not have to keep them. They are available, in order, as the tuple
    `_chain_blocks` of the returned block.

    Port rules:

    - Between neighbours, output 0 of a block is connected to input 0 of the
      next one, exactly as connect(blocks[0], blocks[1], ...) does.
    - The inputs of the chain are the inputs of the first block and the
      outputs of the chain are the outputs of the last block: port i of the
      chain is connected to port i of that block and has the same item size.
    - The number of ports is taken from the input signature of the first block
      and from the output signature of the last block. It is min_streams() of
      that signature: a source as first block gives a chain without inputs, a
      sink as last block gives a chain without outputs, and a block that needs
      two inputs gives a chain with two inputs.
    - For a block with a variable number of ports the chain gets the minimum
      number, but at least one if the block allows any port (so a signature of
      1 to unlimited, or 0 to unlimited, streams gives one port). Subclass
      hier_block2 if more of the optional ports are needed.

    The buffer types of the signatures are not carried over; the chain uses
    the default buffer type on its ports. Message ports are not handled: the
    chain has none, and message ports of the blocks are not connected.
    """
    if not isinstance(name, str):
        raise TypeError(f"chain name must be a str, not {type(name).__name__}")
    if not blocks:
        raise ValueError("At least one block required for chain")
    for position, block in enumerate(blocks):
        if not hasattr(block, "to_basic_block"):
            raise TypeError(
                f"chain element {position} is not a block: {type(block).__name__} object has no to_basic_block()")

    first = blocks[0].to_basic_block()
    last = blocks[-1].to_basic_block()
    in_sizes = _chain_port_sizes(first.input_signature())
    out_sizes = _chain_port_sizes(last.output_signature())

    hier = hier_block2(name, _chain_io_signature(in_sizes), _chain_io_signature(out_sizes))
    # Python blocks that are only referenced from C++ get garbage collected.
    hier._chain_blocks = tuple(blocks)

    if len(blocks) > 1:
        hier.connect(*blocks)
    elif not in_sizes and not out_sizes:
        hier.connect(blocks[0])
    for port in range(len(in_sizes)):
        hier.connect((hier, port), (first, port))
    for port in range(len(out_sizes)):
        hier.connect((last, port), (hier, port))
    return hier
