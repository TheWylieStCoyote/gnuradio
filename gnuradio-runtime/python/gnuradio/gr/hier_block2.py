#
# Copyright 2006,2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import collections.abc as _abc
import functools
import warnings as _warnings

from .gr_python import hier_block2_pb
from .gr_python import logger
from .gateway import _check_port_names
from .gateway import gateway_block as _gateway_block
from .gateway import _hier_port_types
from .gateway import _make_stream_ports
from .gateway import PortTypeWarning
from .gateway import py_io_signature as _py_io_signature
from .gateway import _missing_arguments
from .gateway import _split_signature
from .gateway import _to_py_io_signature
from .gateway import _UNSET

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


def _hier_signature(sig, name, which):
    """
    Read the input or output signature given to a hier block. Returns
    (signature, types, names): the object to make the C++ block with,
    and, if sig gives numpy types, their gr.py_io_signature and the
    names of a mapping. A gr.io_signature, and anything that is not one
    of the forms with numpy types, is returned as it is, for the C++
    constructor to take or to reject.
    """
    what = "hier_block2 '{}': {} signature".format(name, which)
    if sig is None:
        sig = ()
    if isinstance(sig, _abc.Mapping):
        for key in sig:
            if not isinstance(key, str):
                raise ValueError("{}: the keys of a mapping are the names of the ports, as in "
                                 "{{'iq': numpy.complex64}}; {!r} is not a name".format(what, key))
        plain, names = _split_signature(sig, what)
    elif isinstance(sig, (list, tuple, _py_io_signature)):
        plain, names = sig, None
    else:
        return sig, None, None

    if type(plain) is not _py_io_signature:
        if any(item is None for item in plain):
            raise ValueError("{}: every port needs an item type, not None".format(what))
    try:
        types = _to_py_io_signature(plain)
    except Exception as err:
        raise type(err)("{}: {}".format(what, err)) from None
    if type(plain) is not _py_io_signature:
        for port, item in enumerate(types.port_types(len(plain))):
            if item.itemsize == 0 or item.hasobject:
                raise ValueError("{}: {!r}, given for port {}, is not an item type of fixed size".format(
                    what, plain[port], port))
    return types.gr_io_signature(), types, names


def _merge_port_names(keyword_names, mapping_names, name, which):
    """The names of one side of a hier block, from {which}_names and from a mapping signature."""
    if mapping_names is None or keyword_names is None:
        return mapping_names if keyword_names is None else keyword_names
    if keyword_names != mapping_names:
        raise ValueError("hier_block2 '{}': {}_names ({}) differs from the names in the mapping given as {} "
                         "signature ({}); give the names once".format(
                             name, which, ', '.join(keyword_names), which, ', '.join(mapping_names)))
    return mapping_names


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


def _item_type(hier, block, port, as_source):
    """
    The numpy dtype of the items (with their shape) of a port of block
    in a connection made in hier; None if only their size is known.
    """
    if isinstance(block, _gateway_block):
        signature = block.out_sig() if as_source else block.in_sig()
    else:
        # Inside a hier block its own inputs are sources, its outputs destinations
        signature = _hier_port_types(block, 'input' if as_source is (block is hier) else 'output')
        if signature is None:
            return None
    return signature.port_types(port + 1)[port]


def _connect_warning(hier, src_block, src_port, dst_block, dst_port):
    """
    The text of the gr.PortTypeWarning for a connection made in hier,
    or None. There are two: items of the same size but another type on
    two ports whose types are known (Python blocks and Python hier
    blocks declared with numpy types); and a port of hier itself,
    declared with a numpy type, connected inside to a port of any block
    with items of another size, which the C++ connect does not check.
    """
    try:
        src_type = _item_type(hier, src_block, src_port, True)
        dst_type = _item_type(hier, dst_block, dst_port, False)
        if src_type is None or dst_type is None:
            if not (src_block is hier and src_type is not None or dst_block is hier and dst_type is not None):
                return None
        elif src_type == dst_type:
            return None
        src = _make_stream_ports(src_block, 'input' if src_block is hier else 'output', src_port)
        dst = _make_stream_ports(dst_block, 'output' if dst_block is hier else 'input', dst_port)
        if src.itemsize != dst.itemsize:
            if src_block is not hier and dst_block is not hier:
                return None
            known = src.dtype is not None and dst.dtype is not None
            return ("connect: inside {}, {} is {} and is connected to {}, which {} {}: the item sizes differ. "
                    "This connection is accepted now, but the flowgraph will not start with it".format(
                        _describe_block(hier), src._port_text(),
                        src._type_text(known, not known and src.dtype is not None), dst._port_text(),
                        'is' if dst_block is hier else 'expects',
                        dst._type_text(known, not known and dst.dtype is not None)))
        if src_type is None or dst_type is None:
            return None
        # The same samples in another arrangement, as (4, 8) and 32
        if src_type.base == dst_type.base:
            return None
        # int8 and uint8 are both used for a byte
        if src_type.base.kind in 'iu' and dst_type.base.kind in 'iu' and \
                src_type.base.itemsize == dst_type.base.itemsize == 1:
            return None
        return ("connect: {} is {} and {} {} {}: both are {} bytes per item, so they are connected, but "
                "the items will be read as the other type. If this is intended, ignore gr.PortTypeWarning "
                "with warnings.filterwarnings".format(src._port_text(), src._type_text(True), dst._port_text(),
                                                      'is' if dst_block is hier else 'expects',
                                                      dst._type_text(True), src.itemsize))
    except Exception:
        return None


def _multiple_endpoints(func):
    # connect, and not disconnect, explains an item size mismatch and
    # warns about items of the same size but another type
    explain = func.__name__ == 'connect'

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
                # Both ends Python blocks or Python hier blocks, whose
                # item types may be known, or one end this block itself.
                # Written out to cost next to nothing for C++ blocks.
                src_block = points[i]
                if type(src_block) is tuple or type(src_block) is list:
                    src_block = src_block[0]
                dst_block = points[i + 1]
                if type(dst_block) is tuple or type(dst_block) is list:
                    dst_block = dst_block[0]
                if dst_block is self or (isinstance(src_block, _typed_blocks) and
                                         (src_block is self or isinstance(dst_block, _typed_blocks))):
                    message = _connect_warning(self, src_block, src_port, dst_block, dst_port)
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

    The stream ports are declared as for a Python block, with numpy types, and a mapping also names them:

        class channel(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "channel",
                                        in_sig=[numpy.complex64],
                                        out_sig={"power": numpy.float32, "spectrum": (numpy.float32, 1024)})
                self.detector = detector()
                self.connect(self, self.detector)
                self.connect((self.detector, 0), (self, "power"))
                self.connect((self.detector, 1), (self, "spectrum"))

        blk = channel()
        tb.connect(src, blk)
        tb.connect((blk, "power"), snk)
        gr.stream_ports(blk)[1][1].vlen     # 1024; and .dtype, .name, .itemsize

    or with gr.io_signature objects, which give the size of the items in bytes only:

        gr.hier_block2.__init__(self, "channel", gr.io_signature(1, 1, gr.sizeof_gr_complex),
                                gr.io_signature.makev(2, 2, [gr.sizeof_float, 1024 * gr.sizeof_float]))
    """

    def __init__(self, name: str, input_signature=_UNSET, output_signature=_UNSET, underlying_impl=None,
                 *, input_names=None, output_names=None, in_sig=_UNSET, out_sig=_UNSET):
        """
        Create a hierarchical block with a given name and I/O signatures.

        Wrap the methods of the underlying C++ `hier_block_pb` in an impl
        object, and add the methods of that to this object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        input_signature and output_signature are required. in_sig and out_sig (keyword only) are other
        names for them, the names that Python blocks use: `gr.hier_block2("name", in_sig=..., out_sig=...)`.
        Each of the two is, independently of the other, one of:

        - a gr.io_signature: the number of ports and the size of their items in bytes. The type of the
          items is not known.
        - a list or tuple with one numpy type per port, as for a Python block: `[numpy.complex64]`,
          `[numpy.float32, (numpy.float32, 1024)]` (the second port carries vectors of 1024), `[]` for no
          ports.
        - a mapping from port name to numpy type, which also names the ports:
          `{"power": numpy.float32, "spectrum": (numpy.float32, 1024)}`.
        - a gr.py_io_signature.
        - None: no ports.

        With numpy types the block knows what its ports carry: gr.stream_ports(block) gives the dtype,
        shape and vlen of each port, and connect() uses them to explain an item size mismatch and for
        gr.PortTypeWarning (see connect). A hier block has a fixed number of ports in every form.

        input_names and output_names (keyword only, optional) name the stream ports: a sequence with one
        name per port of the signature, each a valid Python identifier. A mapping does the same; names
        given both ways must be the same. connect() and disconnect() then accept the name in place of
        the port number, outside the block as in `tb.connect(src, (hier, "iq"))` and inside it as in
        `self.connect((self, "iq"), blk)`.

        underlying_impl is for gr.top_block: an existing C++ block to wrap. The two signatures are then
        not used, whatever they are.
        """
        if in_sig is not _UNSET:
            if input_signature is not _UNSET:
                raise TypeError("hier_block2.__init__() got both input_signature and in_sig, which are two "
                                "names for the same argument")
            input_signature = in_sig
        if out_sig is not _UNSET:
            if output_signature is not _UNSET:
                raise TypeError("hier_block2.__init__() got both output_signature and out_sig, which are two "
                                "names for the same argument")
            output_signature = out_sig
        missing = [which for which, given in (('input_signature', input_signature),
                                              ('output_signature', output_signature)) if given is _UNSET]
        if missing:
            raise _missing_arguments('hier_block2', missing)

        in_types = out_types = in_names = out_names = None
        if not underlying_impl:
            input_signature, in_types, in_names = _hier_signature(input_signature, name, 'input')
            output_signature, out_types, out_names = _hier_signature(output_signature, name, 'output')
        self._impl = underlying_impl or hier_block2_pb(name, input_signature, output_signature)
        # The numpy types of the ports, as gr.py_io_signature, where they were given
        self._gr_port_types = (in_types, out_types)
        self._gr_port_names = (
            _merge_port_names(_hier_port_names(input_names, self._impl, name, 'input'), in_names, name, 'input'),
            _merge_port_names(_hier_port_names(output_names, self._impl, name, 'output'), out_names, name, 'output'))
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
        name (str) or None for a port without name. The ports of a hier block have names if the input
        signature was given as a mapping or input_names was given when it was made.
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
        hier block whose signature is a mapping or that was made with input_names /
        output_names:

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

        Python blocks know the type of their items, and so do Python hier blocks whose
        ports were declared with numpy types; a C++ block, or a hier block made with a
        gr.io_signature, is described by its item size (see gr.stream_ports). Between two
        blocks that know their types, items of the same size but of another type
        (4 x complex64 into 8 x float32, float32 into int32) are connected as before, with
        a gr.PortTypeWarning.

        Inside a hier block, the item size of its own ports is not compared with that of
        the inner ports when they are connected, only when the flowgraph is started. If the
        ports of the hier block were declared with numpy types, such a connection
        (`self.connect(self, inner)` with other item sizes) gets a gr.PortTypeWarning that
        says what both sides are.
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


# What can know the type of its items: Python blocks and Python hier blocks
_typed_blocks = (_gateway_block, hier_block2)
