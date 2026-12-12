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
from .gr_python import logger
from .gateway import _check_port_names
from . import connect_syntax as _connect_syntax

import pmt


def _describe_block(block):
    try:
        return "{} '{}'".format(type(block).__name__, block.name())
    except Exception:
        return type(block).__name__


def _port_index(hier, func_name, block, name, as_source):
    """
    The number of the stream port of block called name. A source is
    looked up among the outputs of the block and a destination among
    its inputs; for the hier block itself it is the other way round,
    since its inputs are sources inside it.
    """
    names = getattr(block, '_gr_port_names', None)
    if type(names) is not tuple or len(names) != 2:
        names = ((), ())
    inputs, outputs = (names[0] or (), names[1] or ())
    if as_source is (block is hier):
        kind, other_kind, ports, other_ports = 'input', 'output', inputs, outputs
    else:
        kind, other_kind, ports, other_ports = 'output', 'input', outputs, inputs

    if name in ports:
        return ports.index(name)
    if not any(ports) and not any(other_ports):
        raise ValueError("{}: the ports of {} have no names; use a port number instead of '{}'".format(
            func_name, _describe_block(block), name))
    if name in other_ports:
        hint = " ('{}' is one of its {} ports, but here the block is used as a {})".format(
            name, other_kind, 'source' if as_source else 'destination')
    else:
        hint = ''
    if any(ports):
        listed = "its {} ports are: {}".format(
            kind, ', '.join(str(i) if port is None else port for i, port in enumerate(ports)))
    else:
        listed = "none of its {} ports has a name, use a port number".format(kind)
    raise ValueError("{}: {} has no {} port named '{}'{}; {}".format(
        func_name, _describe_block(block), kind, name, hint, listed))


def _hier_port_names(names, impl, name, which):
    """Check the names given for the inputs or outputs of a hier block."""
    if names is None:
        return None
    what = "hier_block2 '{}': {}_names".format(name, which)
    if isinstance(names, str):
        raise ValueError("{} must be a sequence with one name per port, not the string '{}'".format(what, names))
    names = _check_port_names(names, what)
    signature = impl.input_signature() if which == 'input' else impl.output_signature()
    if not signature.min_streams() == signature.max_streams() == len(names):
        raise ValueError("{} has {} name{}, but the {} signature has {} port{}".format(
            what, len(names), '' if len(names) == 1 else 's', which, signature.max_streams(),
            '' if signature.max_streams() == 1 else 's'))
    return names


def _multiple_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, *points):
        if not points:
            raise ValueError("At least one block required for " + func.__name__)
        if any(type(p) is _connect_syntax.port_chain for p in points):
            # a >> b >> c stands for the endpoints a, b, c
            if len(points) != 1:
                raise ValueError(
                    "{0}: a chain made with >> must be the only argument: write {0}(a >> b >> c) or {0}(a, b, c), "
                    "and call {0} once for each chain".format(func.__name__))
            points = points[0].endpoints
        if len(points) == 1:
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

            edges = list(zip(endp, endp[1:]))
            if any(isinstance(port, str) for _, port in endp):
                # Ports given by name: find the numbers of all of them
                # before the first connection is made. An endpoint in
                # the middle is looked up once as a destination and
                # once as a source. A str port only comes from the
                # (block, port) form, so points[i][0] is its block.
                for i, ((src, src_port), (dst, dst_port)) in enumerate(edges):
                    if isinstance(src_port, str):
                        src_port = _port_index(self, func.__name__, points[i][0], src_port, True)
                    if isinstance(dst_port, str):
                        dst_port = _port_index(self, func.__name__, points[i + 1][0], dst_port, False)
                    edges[i] = ((src, src_port), (dst, dst_port))

            for (src, src_port), (dst, dst_port) in edges:
                func(self, src, src_port, dst, dst_port)

    return wrapped


def _optional_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, src, srcport, dst=None, dstport=None):
        if dst is None and dstport is None:
            try:
                (src, srcport), (dst, dstport) = src, srcport
            except (ValueError, TypeError) as err:
                reason = str(err)
                for point in (src, srcport):
                    # A block is no more iterable than it was, but since it has block[port] Python words
                    # the failure differently. Keep the message.
                    if (getattr(type(point), '__iter__', False) is None and
                            reason.startswith("'") and reason.endswith("' object is not iterable")):
                        reason = "cannot unpack non-iterable {} object".format(reason[1:].rsplit("'", 1)[0])
                        break
                raise ValueError("Unable to coerce endpoints: " + reason)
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

    def __init__(self, name: str, input_signature, output_signature, underlying_impl=None,
                 *, input_names=None, output_names=None):
        """
        Create a hierarchical block with a given name and I/O signatures.

        Wrap the methods of the underlying C++ `hier_block_pb` in an impl
        object, and add the methods of that to this object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        input_names and output_names (keyword only, optional) name the stream ports: a sequence with one
        name per port of the signature, each a valid Python identifier. connect() and disconnect() then
        accept the name in place of the port number, outside the block as in `tb.connect(src, (hier, "iq"))`
        and inside it as in `self.connect((self, "iq"), blk)`.
        """
        self._impl = underlying_impl or hier_block2_pb(name, input_signature, output_signature)
        self._gr_port_names = (_hier_port_names(input_names, self._impl, name, 'input'),
                               _hier_port_names(output_names, self._impl, name, 'output'))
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

    # block[port] and >> for connect(), see connect_syntax.py. A block is not iterable.
    __getitem__ = _connect_syntax._getitem
    __iter__ = None
    __rshift__ = _connect_syntax._rshift
    __rrshift__ = _connect_syntax._rrshift

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A container listed after this class, as in class app(gr.top_block, pubsub), keeps its own
        # self[key], iteration and >>.
        _connect_syntax._keep_mixin_methods(cls)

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

    def input_names(self):
        """
        The names of the input stream ports: a tuple with one entry per port, in port order, which is the
        name (str) or None for a port without name. The ports of a hier block have names if input_names was
        given when it was made.
        """
        names = self._gr_port_names[0]
        if names is None:
            names = (None,) * self._impl.input_signature().min_streams()
        return names

    def output_names(self):
        """
        The names of the output stream ports; see input_names.
        """
        names = self._gr_port_names[1]
        if names is None:
            names = (None,) * self._impl.output_signature().min_streams()
        return names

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

        The port of a (block, port) tuple may be the name of a stream port instead of its
        number, if the block has port names: a Python block whose signature is a mapping
        (in_sig={"iq": numpy.complex64}) or whose work is a gr.ports function, and a Python
        hier block made with input_names / output_names:

            tb.connect((src, 0), (blk, "iq"))
            tb.connect((blk, "power"), snk)

        The position gives the direction: the name of a source is looked up among the
        outputs of the block, the name of a destination among its inputs, so an input and
        an output may have the same name. An endpoint in the middle of a chain is both, and
        its name must exist in both directions. For 'self' it is the other way round
        (`self.connect((self, "iq"), blk)` names an input of the hier block). Names and
        numbers can be mixed. An unknown name, or a name for a block whose ports have none
        (all C++ blocks), raises ValueError before anything is connected. Message ports are
        connected with msg_connect.

        block[port] is a shorter way to write the tuple (block, port), and a >> b >> c a
        way to write the endpoints a, b, c:

            tb.connect(src >> filt >> sink)
            tb.connect(src[1] >> (adder, 1))
            tb.connect(src["iq"] >> det["samples"] >> snk)
            self.connect(self["iq"] >> blk >> self)       # inside a hier block

        >> DOES NOT CONNECT ANYTHING: it only makes the list (a gr.port_chain) that is given
        here. A line `src >> sink` on its own does nothing. A chain must be the only
        argument. This works for Python blocks, hier blocks and C++ blocks, except for a
        class that also derives from a container which has its own self[key] or >> (such as
        a hier block that is also a pubsub): use the tuple form for those.
        """
        self.primitive_connect(*args)

    @_multiple_endpoints
    def disconnect(self, *args):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.

        As in connect, the port of a (block, port) tuple may be the name of a stream port,
        and block[port] and a chain made with >> are accepted: tb.disconnect(src >> filt).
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
