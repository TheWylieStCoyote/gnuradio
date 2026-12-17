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
import operator as _operator

from .gr_python import hier_block2_pb
from .gr_python import logger

import pmt


def _is_fan(point):
    """
    Tell whether an argument of connect() is a fan, i.e. a list of endpoints.

    Only a list can be a fan. A list that starts with a block and an integer
    is the endpoint [block, port], which was accepted before lists got a
    meaning of their own, and stays an endpoint.
    """
    if not isinstance(point, list):
        return False
    if len(point) >= 2 and hasattr(point[0], "to_basic_block"):
        try:
            _operator.index(point[1])
        except TypeError:
            return True
        return False
    return True


def _coerce_endpoint(point):
    if hasattr(point, "to_basic_block"):
        return (point.to_basic_block(), 0)
    return (point[0].to_basic_block(), point[1])


def _coerce_fan(fan, name):
    if not fan:
        raise ValueError("An empty list of endpoints (fan) can not be used in " + name)
    endpoints = []
    for element in fan:
        try:
            if _is_fan(element):
                raise TypeError("a list of endpoints can not contain another one")
            endpoints.append(_coerce_endpoint(element))
        except (ValueError, TypeError, AttributeError, LookupError) as err:
            raise ValueError(
                "Unable to coerce {!r} in a list of endpoints (fan) for {}: every element has to be "
                "a block or a (block, port) tuple: {}".format(element, name, err))
    return endpoints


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
            # All arguments are checked and coerced before func is called for the first time
            fans = [_is_fan(p) for p in points]
            if any(fan and next_fan for fan, next_fan in zip(fans, fans[1:])):
                raise ValueError(
                    "Two lists of endpoints (fans) next to each other are ambiguous in " + func.__name__ +
                    ": use separate calls to say which endpoints are to be joined")
            endp = []
            for p, fan in zip(points, fans):
                if fan:
                    endp.append(_coerce_fan(p, func.__name__))
                else:
                    try:
                        endp.append(_coerce_endpoint(p))
                    except (ValueError, TypeError, AttributeError) as err:
                        raise ValueError("Unable to coerce endpoints: " + str(err))

            for src, src_is_fan, dst, dst_is_fan in zip(endp, fans, endp[1:], fans[1:]):
                if src_is_fan:
                    # fan-in: element i goes to input (given port + i) of dst
                    dst, dst_port = dst
                    for i, (src, src_port) in enumerate(src):
                        func(self, src, src_port, dst, (dst_port + i) if i else dst_port)
                elif dst_is_fan:
                    # fan-out: the one output of src goes to every element
                    src, src_port = src
                    for dst, dst_port in dst:
                        func(self, src, src_port, dst, dst_port)
                else:
                    (src, src_port), (dst, dst_port) = src, dst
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

        A list of endpoints in place of an endpoint is a fan, and wires its elements
        in parallel:

            tb.connect(src, [sink_a, sink_b])       # fan-out
            tb.connect([a, b], adder)               # fan-in
            tb.connect(src, [f1, f2], adder, sink)  # both, in a chain

        Fan-out: the one output of the endpoint in front of the list (output 0 of a
        block, output p of (block, p)) is connected to every element of the list.

        Fan-in: element i of the list is connected to input q + i of the endpoint
        after the list, where q is the port of that endpoint: a and b above go to the
        inputs 0 and 1 of adder, and with (adder, 2) they would go to inputs 2 and 3.

        In a chain every pair of neighbours is wired by these rules, so the last
        example connects src to f1 and to f2, f1 to input 0 and f2 to input 1 of adder,
        and adder to sink.

        Only a list is a fan; a tuple is always an endpoint. Each element of a fan is
        an endpoint itself: a block or a (block, port) tuple. A list of a block
        followed by an integer, [block, port], has always been accepted as the endpoint
        (block, port) and still is one, not a fan; use (block, port) in new code.

        A ValueError is raised, and nothing is connected, if a fan is empty, if one of
        its elements is not an endpoint, if two fans are next to each other (it is
        ambiguous which elements belong together: use separate calls), or if a fan is
        the only argument. All arguments are checked before the first connection is
        made.

        If the flowgraph refuses one of the connections, its exception is passed on
        unchanged; the connections made before it, of a chain or of a fan, stay in
        place.
        """
        self.primitive_connect(*args)

    @_multiple_endpoints
    def disconnect(self, *args):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.

        A list of endpoints is a fan, with the same rules as in connect: the arguments
        that were given to connect, given to disconnect, undo what that call connected.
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
