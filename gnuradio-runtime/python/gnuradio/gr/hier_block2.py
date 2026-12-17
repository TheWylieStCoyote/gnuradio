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
import warnings as _warnings

from .gr_python import hier_block2_pb
from .gr_python import logger
from .gateway import _check_port_names
from .gateway import gateway_block as _gateway_block
from .gateway import _make_stream_ports
from .gateway import PortTypeWarning
from .adapters import _adapter
from .adapters import _index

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


def _endpoint_block(point):
    """The block of an endpoint as it was given to connect."""
    return point if hasattr(point, "to_basic_block") else point[0]


def _mismatch_error(hier, err, src_point, src_port, dst_point, dst_port):
    """
    For the 'itemsize mismatch' error of the C++ connect: an exception of
    the same type whose message is the original one followed by what
    each side is and, where a gr-blocks conversion would fit, which one.
    None for any other error, or if nothing can be added.
    """
    original = str(err)
    if not original.startswith('itemsize mismatch: '):
        return None
    try:
        src_block, dst_block = _endpoint_block(src_point), _endpoint_block(dst_point)
        # Inside a hier block its own inputs are sources, its outputs destinations
        src = _make_stream_ports(src_block, 'input' if src_block is hier else 'output', src_port)
        dst = _make_stream_ports(dst_block, 'output' if dst_block is hier else 'input', dst_port)
        known = src.dtype is not None and dst.dtype is not None
        message = '{}; {} is {}, {} expects {}'.format(
            original,
            src._port_text(), src._type_text(known, not known and src.dtype is not None),
            dst._port_text(), dst._type_text(known, not known and dst.dtype is not None))
        if known and src.dtype == dst.dtype:
            have, want = src.vlen, dst.vlen
            if want == 1 and have > 1:
                message += '. Insert a vector-to-stream conversion (blocks.vector_to_stream)'
            elif have == 1 and want > 1:
                message += '. Insert a stream-to-vector conversion (blocks.stream_to_vector)'
            elif want and have > want and have % want == 0:
                message += ('. Insert a conversion to shorter vectors (blocks.vector_to_stream splits each '
                            'vector of {} into {} of {})'.format(have, have // want, want))
            elif have and want > have and want % have == 0:
                message += ('. Insert a conversion to longer vectors (blocks.stream_to_vector joins {} '
                            'vectors of {} into one of {})'.format(want // have, have, want))
        longer = type(err)(message)
        if type(longer) is not type(err) or str(longer) != message:
            return None
        return longer
    except Exception:
        return None


def _adapter_of(point):
    """The adapter of an endpoint as given to connect, if it has one."""
    if isinstance(point, _adapter):
        return point
    if (type(point) is tuple or type(point) is list) and len(point) > 0 and isinstance(point[0], _adapter):
        return point[0]
    return None


def _neighbour_port(hier, func_name, adapter, point, as_source):
    """
    The gr.stream_port of the endpoint before (as_source) or after an
    adapter, from which the adapter takes its item size.
    """
    try:
        block = _endpoint_block(point)
        port = 0 if block is point else point[1]
        if isinstance(port, str):
            port = _port_index(hier, func_name, block, port, as_source)
        elif _index(port) is None:
            raise TypeError("a port is a number or a name, not {!r}".format(port))
        # Inside a hier block its own inputs are sources, its outputs destinations
        return _make_stream_ports(block, 'input' if as_source is (block is hier) else 'output', _index(port))
    except (TypeError, IndexError, AttributeError) as err:
        raise ValueError("{}: {} takes its item size from the endpoint {} it, which cannot be used: {}".format(
            func_name, adapter._call_text(), 'before' if as_source else 'after', err)) from None


def _resolve_adapters(hier, func_name, points):
    """
    The endpoints of a connect or disconnect call that has adapters
    (gr.to_vector, gr.to_stream) among them, with every adapter replaced
    by its block, and the list of (adapter, block, made) of the adapters
    that become a block in this call. Those are not changed here: the
    caller does that once nothing else can fail before the first edge.
    """
    points = list(points)
    last = len(points) - 1
    fresh = {}
    for i, point in enumerate(points):
        adapter = _adapter_of(point)
        if adapter is None:
            continue
        if adapter is not point:
            if len(point) != 2 or _index(point[1]) != 0:
                raise ValueError("{}: {} has one input and one output, port 0: give it as it is or as "
                                 "(adapter, 0), not as {!r}".format(func_name, adapter._call_text(), point))
        if adapter._block is not None:
            points[i] = adapter._block if adapter is point else (adapter._block, 0)
            continue
        if func_name != 'connect':
            raise ValueError("{}: {}".format(func_name, adapter._not_yet()))
        if any(adapter is other for other in fresh.values()):
            raise ValueError("{}: the same {} is used twice; one adapter is one block. Make another one for "
                             "the second place".format(func_name, adapter._call_text()))
        if i == 0 or i == last:
            raise ValueError(
                "{}: {} cannot be the {} endpoint: it takes its item size from the endpoints before and after "
                "it, as in connect(src, {}, dst)".format(
                    func_name, adapter._call_text(), 'only' if last == 0 else 'last' if i else 'first',
                    adapter._call_text()))
        if i - 1 in fresh:
            raise ValueError(
                "{}: {} and {} are next to each other; an adapter takes its item size from the blocks before "
                "and after it. Put a block between them, or connect the first one in a call of its own and "
                "use it as a block afterwards".format(func_name, fresh[i - 1]._call_text(), adapter._call_text()))
        fresh[i] = adapter

    # The sizes of all of them, then the blocks: no block is made if
    # one of the adapters does not fit
    sized = []
    for i, adapter in fresh.items():
        upstream = _neighbour_port(hier, func_name, adapter, points[i - 1], True)
        downstream = _neighbour_port(hier, func_name, adapter, points[i + 1], False)
        sized.append((i, adapter, upstream, downstream, adapter._sizes(func_name, upstream, downstream)))
    pending = []
    for i, adapter, upstream, downstream, made in sized:
        points[i] = adapter._make(func_name, upstream, downstream, made)
        pending.append((adapter, points[i], made))
    return points, pending


def _same_size_warning(src_block, src_port, dst_block, dst_port):
    """
    The text of the gr.PortTypeWarning for a connection of two Python
    blocks whose items have the same size but another type; None if the
    types agree.
    """
    try:
        src_type = src_block.out_sig().port_types(src_port + 1)[src_port]
        dst_type = dst_block.in_sig().port_types(dst_port + 1)[dst_port]
        if src_type == dst_type or src_type.itemsize != dst_type.itemsize:
            return None
        # The same samples in another arrangement, as (4, 8) and 32
        if src_type.base == dst_type.base:
            return None
        # int8 and uint8 are both used for a byte
        if src_type.base.kind in 'iu' and dst_type.base.kind in 'iu' and \
                src_type.base.itemsize == dst_type.base.itemsize == 1:
            return None
        src = _make_stream_ports(src_block, 'output', src_port)
        dst = _make_stream_ports(dst_block, 'input', dst_port)
        return ("connect: {} is {} and {} expects {}: both are {} bytes per item, so they are connected, but "
                "the items will be read as the other type. If this is intended, ignore gr.PortTypeWarning "
                "with warnings.filterwarnings".format(src._port_text(), src._type_text(True), dst._port_text(),
                                                      dst._type_text(True), src.itemsize))
    except Exception:
        return None


def _multiple_endpoints(func):
    # connect, and not disconnect, explains an item size mismatch and
    # warns about items of the same size but another type
    explain = func.__name__ == 'connect'

    @functools.wraps(func)
    def wrapped(self, *points):
        adapters = ()
        for point in points:
            if isinstance(point, _adapter) or ((type(point) is tuple or type(point) is list) and
                                               len(point) > 0 and isinstance(point[0], _adapter)):
                # gr.to_vector, gr.to_stream: from here on the blocks
                # they stand for are the endpoints
                points, adapters = _resolve_adapters(self, func.__name__, points)
                break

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

            # Nothing was connected so far and all that can be checked
            # was: the new adapters are blocks of this flowgraph now
            for adapter, block, made in adapters:
                adapter._block, adapter._made = block, made

            if not explain:
                for (src, src_port), (dst, dst_port) in edges:
                    func(self, src, src_port, dst, dst_port)
                return

            for i, ((src, src_port), (dst, dst_port)) in enumerate(edges):
                try:
                    func(self, src, src_port, dst, dst_port)
                except Exception as err:
                    longer = _mismatch_error(self, err, points[i], src_port, points[i + 1], dst_port)
                    if longer is None:
                        raise
                    try:
                        raise longer from err
                    finally:
                        # or this frame and the traceback keep each
                        # other, and with them the blocks, alive
                        del longer
                # Both ends Python blocks: their item types are known.
                # Written out to cost next to nothing for C++ blocks.
                src_block = points[i]
                if type(src_block) is tuple or type(src_block) is list:
                    src_block = src_block[0]
                if isinstance(src_block, _gateway_block):
                    dst_block = points[i + 1]
                    if type(dst_block) is tuple or type(dst_block) is list:
                        dst_block = dst_block[0]
                    if isinstance(dst_block, _gateway_block):
                        message = _same_size_warning(src_block, src_port, dst_block, dst_port)
                        if message is not None:
                            _warnings.warn(message, PortTypeWarning, stacklevel=2)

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

        The two ends of a connection must have items of the same size in bytes. If they
        do not, the ValueError says what each side is and, where one would fit, which
        gr-blocks conversion to insert:

            itemsize mismatch: fft0:0 using 8192, sink0:0 using 8; output 0 of fft 'fft'
            is complex64 x 1024, input 0 of sink 'sink' expects complex64 (a stream).
            Insert a vector-to-stream conversion (blocks.vector_to_stream)

        Python blocks know the type of their items; a C++ block or a hier block is
        described by its item size (see gr.stream_ports). Between two Python blocks,
        items of the same size but of another type (4 x complex64 into 8 x float32,
        float32 into int32) are connected as before, with a gr.PortTypeWarning.

        A conversion between a stream and vectors can be written in the chain as an
        adapter, gr.to_vector(n) or gr.to_stream(), which takes its item size from the
        endpoints before and after it and becomes one gr-blocks block:

            tb.connect(src, gr.to_vector(1024), fft, gr.to_stream(), sink)

        Nothing is inserted unless it is written. All adapters of a call are worked out,
        and their errors raised, before anything is connected. See gr.to_vector.
        """
        self.primitive_connect(*args)

    @_multiple_endpoints
    def disconnect(self, *args):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.

        As in connect, the port of a (block, port) tuple may be the name of a stream port.
        An adapter (gr.to_vector, gr.to_stream) that was used in connect stands for its block.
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
