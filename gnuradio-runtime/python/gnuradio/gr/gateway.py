#
# Copyright 2011-2012, 2018, 2020 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import numpy
import ctypes
import collections.abc

import pmt

from . import gr_python as gr
from . import _msg_types
from .gr_python import io_signature  # , io_signaturev
from .gr_python import block_gateway


########################################################################
# Magic to turn pointers into numpy arrays
# http://docs.scipy.org/doc/numpy/reference/arrays.interface.html
########################################################################
def pointer_to_ndarray(addr, dtype, nitems):
    class array_like(object):
        __array_interface__ = {
            'data': (int(addr), False),
            'typestr': dtype.base.str,
            'descr': dtype.base.descr,
            'shape': (nitems,) + dtype.shape,
            'strides': None,
            'version': 3
        }
    return numpy.asarray(array_like()).view(dtype.base)

########################################################################
# io_signature for Python
########################################################################


class py_io_signature(object):
    """
    Describes the type/number of ports for block input or output.
    """

    # Minimum and maximum number of ports, and a list of numpy types.
    def __init__(self, min_ports, max_ports, type_list):
        """
        Args:

        min_ports (int): minimum number of connected ports.

        max_ports (int): maximum number of connected ports. -1 indicates
        no limit.

        type_list (list[str]): numpy type names for each port. If the
        number of connected ports is greater than the number of types
        provided, the last type in the list is repeated.
        """
        self.__min_ports = min_ports
        self.__max_ports = max_ports
        self.__types = tuple(numpy.dtype(t) for t in type_list)

    def gr_io_signature(self):
        """
        Make/return a gr.io_signature. A non-empty list of sizes is
        required, even if there are no ports.
        """
        return io_signature.makev(self.__min_ports, self.__max_ports,
                                  [t.itemsize for t in self.__types] or [0])

    def port_types(self, nports):
        """
        Return data types for the first nports ports. If nports is
        smaller than the provided type list, return a truncated list. If
        larger, fill with the last type.
        """
        ntypes = len(self.__types)
        if ntypes == 0:
            return ()
        if nports <= ntypes:
            return self.__types[:nports]
        return self.__types + (self.__types[-1],) * (nports - ntypes)

    def __iter__(self):
        """
        Return the iterator over the maximum ports type list.
        """
        return iter(self.port_types(self.__max_ports))

    def __hash__(self):
        return hash((self.__min_ports, self.__max_ports, self.__types))

########################################################################
# Message handlers declared with a decorator
########################################################################


class _by_annotation(object):
    """ The default of convert in msg_handler() """

    def __repr__(self):
        return "<by the annotation>"


_BY_ANNOTATION = _by_annotation()


def msg_handler(port, *, convert=_BY_ANNOTATION):
    """
    Make a method of a Python block the handler of an input message port.

        class my_block(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "my_block", None, None)

            @gr.msg_handler("in")
            def handle(self, msg):
                ...

    When the block is constructed, its base class registers the input message
    port and sets the method as its handler, as these two lines in __init__
    did:

        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)

    This works in every kind of Python block (gr.basic_block, gr.sync_block,
    gr.decim_block, gr.interp_block). The port exists once the __init__ of
    that base class has returned. The method is left as it is and can still
    be called directly.

    Args:
    port (str): name of the input message port. It is the only positional
    argument; the options are keyword-only.

    convert (bool): False gives the method the message as it arrives, a
    PMT. With True the method gets a Python value, what
    ``pmt.to_python()`` makes of the message:

        @gr.msg_handler("freq", convert=True)
        def set_freq(self, freq):       # a float, not a PMT
            self.freq = freq

    Left out, the annotation of the parameter decides: a method whose
    message parameter has none, or pmt.pmt_base, gets the PMT, as with
    False. Any other annotation is the type of the port, see below.

    See ``gr.pdu_handler()`` for a handler of PDUs.

    The type of the port:

        @gr.msg_handler("freq")
        def set_freq(self, freq: float):
            self.freq = freq

    The annotation of the parameter that takes the message declares what
    the port accepts. Each message is converted to a Python value and
    checked. One of another type raises a gr.MessageTypeError, a TypeError,
    and the method is not called:

        tuner(3): message port 'freq', handler set_freq: expected float,
        received str ('fast')

    - The types: float, int, complex, bool, str, bytes, None, dict, list
      and tuple, also with parameters (typing.List[float], typing.Dict[str,
      float]), numpy scalar types, arrays (numpy.ndarray,
      numpy.typing.NDArray[numpy.float32], gr.Array[numpy.float32]), PDUs
      (gr.PDU[numpy.uint8], which gives the method a gr.PDU), classes
      made with gr.message_class, of which the method gets an instance,
      typing.TypedDict, and typing.Union, typing.Optional and
      typing.Literal of these.
    - An int is accepted for a float and for a complex, a float for a
      complex; a bool is not accepted for an int. The value is handed over
      as it is, an int stays an int. A method annotated with a numpy scalar
      type (numpy.float32) gets its value as that type, and one annotated
      with bytes gets the bytes of a u8vector.
    - typing.Any (or object) converts and checks nothing: the same as
      convert=True without annotation. pmt.pmt_base converts nothing.
    - With convert=True the annotation is used in the same way; an
      annotation of pmt.pmt_base is then a TypeError. With convert=False
      the annotation is ignored: the method gets the PMT and the type of
      the port is unknown.
    - The type belongs to the port, as declared where the port is named:
      stacked decorators give all their ports the type of the one
      parameter, and an override that is not decorated keeps the type of
      the method it overrides, whatever its own annotations.
    - An annotation that is no such type raises a TypeError when the class
      is defined. One written as a str, as all are under ``from __future__
      import annotations``, is looked up when a block is constructed, in
      the module of the method and in the class; one that can't be found
      there (a class defined inside of a function) is a TypeError then.
    - Only messages that arrive at the port are checked, not direct calls
      of the method.
    - The check costs a fraction of what the conversion costs.

    - Stack the decorator to have one method handle several ports.
    - Handlers are inherited. A subclass that overrides a handler without
      decorating it keeps the ports, and its method is the one called. If it
      decorates the override, the ports named there replace the inherited ones
      of that method. Setting the name to None in the subclass removes the
      handler and its ports.
    - A port can have one handler only: two methods of a class naming the same
      port raise a ValueError when the block is constructed. Between a class
      and its base, the class wins.
    - Registering the port or setting another handler for it by hand in
      __init__ still works; whatever is set last is used.

    More on convert=True:

    - Only messages that arrive at the port are converted. A direct call,
      ``blk.set_freq(915e6)``, calls the method with what it is given.
    - The conversion belongs to the port, as declared where the port is
      named. An override that is not decorated keeps the ports and with them
      the conversion: it gets Python values too. A decorated override says
      anew, for each port it names, whether to convert.
    - Stacked decorators may differ: the method then gets a PMT from one
      port and a Python value from the other. Naming one port both with and
      without convert=True raises a ValueError when the class is defined.
    - A message that can't be converted raises a ValueError that names the
      block, the port and the handler, and the method is not called. That is
      a message holding a PMT without a Python counterpart: a C++ object
      (``p.is_any()``) or a symbol that is not valid UTF-8. The error is
      raised where one raised by the method itself would be, in the thread of
      the scheduler that delivers the message, with the same consequences.
    - block.msg_handlers[pmt.intern(port)] is what is called with the PMT:
      for such a port a function that converts and then calls the method.

    Raises TypeError if port is not a str (as when the parentheses are left
    out: write @gr.msg_handler("in")), if convert is not a bool or if what
    is decorated is no function, and ValueError if the name is empty.
    """
    if convert is _BY_ANNOTATION:
        return _msg_handler_decorator("msg_handler", port, _BY_ANNOTATION)
    if not isinstance(convert, bool):
        # checked after the port, to keep the errors for a wrong port
        _check_msg_port("msg_handler", port)
        raise TypeError("msg_handler: convert must be True or False, not %s" %
                        type(convert).__name__)
    return _msg_handler_decorator("msg_handler", port, _CONVERT_PYTHON if convert else None)


def pdu_handler(port):
    """
    Make a method of a Python block the handler of an input message port
    that receives PDUs. The method gets the two parts of each PDU as Python
    objects, the metadata as a dict and the data as a numpy array:

        class my_block(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "my_block", None, None)

            @gr.pdu_handler("pdus")
            def handle(self, meta, data):
                ...

    The port is registered and the handler set as by ``gr.msg_handler()``,
    and all that is said there about stacking, inheritance and overriding
    holds: an override that is not decorated still gets (meta, data).

    meta and data are what ``pmt.split_pdu()`` returns: the dict made by
    ``pmt.to_python()`` of the metadata, empty if there is none, and a copy
    of the data as an array of the dtype of the uniform vector. The copy
    belongs to the handler, which may change it. A direct call of the method
    calls it with what it is given.

    A message that is not a PDU (a pair of a dict and a uniform vector)
    raises a TypeError, as ``pmt.split_pdu()`` does, that names the block,
    the port and the handler; metadata that can't be converted raises such a
    ValueError. The method is not called. The error is raised where one
    raised by the method itself would be, in the thread of the scheduler
    that delivers the message, with the same consequences.

    A method can't be both a pdu_handler and a msg_handler, as the two are
    called with different arguments: that raises a ValueError when the class
    is defined.

    Annotations of the two parameters declare what the PDUs are:

        @gr.pdu_handler("pdus")
        def handle(self, meta: dict, data: gr.Array[np.uint8]):
            ...

    The port then has the type gr.PDU[numpy.uint8, dict], and a PDU with
    other data raises a gr.MessageTypeError, a TypeError, that names the
    block, the port, the handler, the type expected and what arrived. The
    annotation of data is an array type (numpy.ndarray,
    numpy.typing.NDArray[...], gr.Array[...]), that of meta a dict type;
    either may be left out. Without annotations the port has the type
    gr.PDU. All that ``gr.msg_handler()`` says about annotations holds.

    Raises TypeError if port is not a str (as when the parentheses are left
    out: write @gr.pdu_handler("pdus")) or if what is decorated is no
    function, and ValueError if the name is empty.
    """
    return _msg_handler_decorator("pdu_handler", port, _CONVERT_PDU)


# How the message is converted for a handler; None is not at all. Kept by
# port in the __gr_msg_convert__ of the function, for the ports that have one.
_CONVERT_PYTHON = 'python'
_CONVERT_PDU = 'pdu'
# as _CONVERT_PYTHON, asked for by an annotation and not with convert=True
_CONVERT_TYPED = 'typed'


def _check_msg_port(decorator, port):
    if not isinstance(port, str):
        if callable(port):
            raise TypeError(
                "%s needs the name of the port: write @gr.%s(\"%s\"), "
                "not @gr.%s" % (decorator, decorator,
                                "pdus" if decorator == "pdu_handler" else "in", decorator))
        raise TypeError("%s: the name of the port must be a str, not %s" %
                        (decorator, type(port).__name__))
    if not port:
        raise ValueError("%s: the name of the port is empty" % decorator)


def _msg_handler_decorator(decorator, port, decorator_mode):
    _check_msg_port(decorator, port)

    def decorate(function):
        if not callable(function):
            raise TypeError("%s(%r) must decorate a method, not %s" %
                            (decorator, port, type(function).__name__))
        ports = getattr(function, '__gr_msg_ports__', ())
        modes = getattr(function, '__gr_msg_convert__', {})
        name = getattr(function, '__name__', repr(function))
        for other in ports:
            if (modes.get(other) == _CONVERT_PDU) != (decorator_mode == _CONVERT_PDU):
                raise ValueError(
                    "%s: a method can't be both a msg_handler and a pdu_handler (ports %r and "
                    "%r), as the two are called with different arguments" % (name, other, port))
        mode = decorator_mode
        if mode is _BY_ANNOTATION:
            # the PMT for a method that does not say what it wants
            mode = _CONVERT_TYPED
            if all(annotation is _msg_types.EMPTY or annotation is pmt.pmt_base
                   for annotation in _msg_types.annotations(function)):
                mode = None
        if mode is not None and not any(isinstance(annotation, str) for annotation in
                                        _msg_types.annotations(function, 2 if mode == _CONVERT_PDU else 1)):
            # a wrong annotation is reported now; one that is a str can't
            # be looked up before the class and its module are complete
            _handler_types(function, mode)
        if port in ports and (modes.get(port) is None) != (mode is None):
            raise ValueError(
                "%s: the message port %r is named both with and without convert=True" %
                (name, port))
        # in the order they are written, for stacked decorators
        function.__gr_msg_ports__ = (port,) + tuple(p for p in ports if p != port)
        if mode is not None:
            modes = dict(modes)
            modes[port] = mode
            function.__gr_msg_convert__ = modes
        return function

    return decorate


def _msg_handler_declarations(cls):
    """
    The handlers that the methods of cls and of its bases declare with
    msg_handler and pdu_handler: a list of (name of the port, name of the
    method, how the message is converted).
    """
    return [declaration[:3] for declaration in _msg_handler_table(cls)]


def _msg_handler_table(cls):
    """
    As _msg_handler_declarations(), with a fourth item: the function that
    names the port, which is the one whose annotations count.
    """
    handlers = {}   # port -> (method, class that declares it, conversion)
    decided = set()  # methods of which a more derived class has declared the ports
    for klass in cls.__mro__:
        for name, attr in tuple(vars(klass).items()):
            if name in decided:
                continue
            if attr is None:
                # removed by this class
                decided.add(name)
                continue
            declared = getattr(attr, '__dict__', {})
            ports = declared.get('__gr_msg_ports__')
            if ports is None:
                continue
            decided.add(name)
            modes = declared.get('__gr_msg_convert__', {})
            for port in ports:
                other = handlers.get(port)
                if other is None:
                    handlers[port] = (name, klass, modes.get(port), attr)
                elif other[1] is klass and other[0] != name:
                    raise ValueError(
                        "%s: the message port %r has two handlers, %s and %s" %
                        (klass.__name__, port, other[0], name))
    return [(port, name, mode, function) for port, (name, _, mode, function) in handlers.items()]


def _declared_msg_handlers(cls):
    """
    The handlers that the methods of cls and of its bases declare with
    msg_handler and pdu_handler: a list of (name of the port, name of the
    method).
    """
    return [(port, name) for port, name, _ in _msg_handler_declarations(cls)]


def _handler_types(function, mode, cls=None):
    """
    What the annotations of a handler say, for a port named with mode: a
    pair of the spec of _msg_types to check the messages with, None if
    there is nothing to check, and the spec of the port, None if its type
    is unknown. The first is raw for a handler that is to get the PMT.
    Raises TypeError for annotations that are no message types.
    """
    name = getattr(function, '__qualname__', None) or getattr(function, '__name__', repr(function))
    if mode == _CONVERT_PDU:
        meta, data = _msg_types.handler_spec(function, cls, 2)
        for what, spec, kinds in (("data", data, _msg_types.ARRAY_SPECS), ("metadata", meta, _msg_types.DICT_SPECS)):
            if spec is not None and not (isinstance(spec, kinds) or (spec.unknown and not spec.raw)):
                raise TypeError("%s: the %s of a PDU is %s, which %s is not" % (
                    name, what, "a numpy array (annotate it with numpy.ndarray, numpy.typing.NDArray[dtype] "
                    "or gr.Array[dtype])" if what == "data" else "a dict", spec.text))
        if (meta is None or meta.unknown) and (data is None or data.unknown):
            return None, _msg_types.compile_type(_msg_types.PDU)
        dtype = _msg_types.typing.Any if data is None or data.unknown else data.dtype
        if meta is None or meta.unknown:
            spec = _msg_types.compile_type(_msg_types.PDU[dtype])
        else:
            spec = _msg_types.compile_type(_msg_types.PDU[dtype, meta.declared])
        return spec, spec
    spec, = _msg_types.handler_spec(function, cls)
    if spec is None:
        return None, None
    if spec.raw:
        if mode == _CONVERT_PYTHON:
            raise TypeError("%s: convert=True gives the method a Python value, and its annotation says "
                            "that it takes a PMT" % name)
        return spec, None
    if spec.unknown:
        return None, None
    return spec, spec


def _converting_handler(block, port, name, mode, spec=None):
    """
    The function that C++ calls with a message for a port whose handler
    wants Python values: it converts the message and calls the method called
    name of block. The method is looked up for every message, as C++ does
    for a handler that gets the PMT. With a spec of _msg_types, the message
    is also checked against that type.
    """
    def error_prefix():
        return "%s: message port %r, handler %s: " % (block.gateway.identifier(), port, name)

    if spec is not None:
        from_pmt = spec.from_pmt
        type_error = _msg_types.MessageTypeError
        unpack = mode == _CONVERT_PDU
        what = "PDU can't be converted to Python values" if unpack else \
            "message can't be converted to a Python value"

        def handler(msg):
            try:
                value = from_pmt(msg)
            except type_error as error:
                raise error.with_context(error_prefix()) from error.__cause__
            except ValueError as error:
                raise ValueError("%sthe %s: %s" % (error_prefix(), what, error)) from error
            if unpack:
                return getattr(block, name)(value[0], value[1])
            return getattr(block, name)(value)
    elif mode == _CONVERT_PDU:
        split_pdu = pmt.split_pdu

        def handler(msg):
            try:
                meta, data = split_pdu(msg)
            except TypeError as error:
                raise TypeError(error_prefix() + str(error)) from error
            except ValueError as error:
                raise ValueError("%sthe PDU can't be converted to Python values: %s" %
                                 (error_prefix(), error)) from error
            return getattr(block, name)(meta, data)
    else:
        to_python = pmt.to_python

        def handler(msg):
            try:
                value = to_python(msg)
            except ValueError as error:
                raise ValueError("%sthe message can't be converted to a Python value: %s" %
                                 (error_prefix(), error)) from error
            return getattr(block, name)(value)

    # The name of the attribute of the block that C++ looks up. No method
    # has a name with a colon; set_msg_handler() takes the name from here.
    handler.__name__ = "_gr_msg_handler:" + port
    handler.__qualname__ = "%s.%s" % (type(block).__name__, handler.__name__)
    return handler


########################################################################
# Message ports declared on the class of a block
########################################################################


def _msg_port_name(port):
    """ The name of a message port given as a str or as a symbol PMT, or None """
    if isinstance(port, str):
        return port
    if isinstance(port, pmt.pmt_base) and pmt.is_symbol(port):
        return pmt.symbol_to_string(port)
    return None


def _declared_msg_outputs(cls):
    """
    The names in msg_outputs of cls and of its base classes, those of the base
    classes first, each once.
    """
    names = []
    for klass in reversed(cls.__mro__):
        declared = klass.__dict__.get('msg_outputs')
        if declared is None:
            continue
        if isinstance(declared, (str, bytes, pmt.pmt_base)):
            raise TypeError("%s.msg_outputs must be a list of names of message ports, not %s: "
                            "write msg_outputs = [%r]" % (klass.__name__, type(declared).__name__, declared))
        try:
            declared = list(declared)
        except TypeError:
            raise TypeError("%s.msg_outputs must be a list of names of message ports, not %s" % (
                klass.__name__, type(declared).__name__)) from None
        for port in declared:
            name = _msg_port_name(port)
            if name is None:
                raise TypeError("%s.msg_outputs: the name of a message port must be a str, not %s: %r" % (
                    klass.__name__, type(port).__name__, port))
            if name not in names:
                names.append(name)
    return names


def _declared_msg_output_types(cls):
    """
    The types that msg_outputs of cls and of its base classes give to
    ports, where they are mappings: {name of the port: spec of _msg_types}.
    A class says anew what its base classes said of a port.
    """
    types = {}
    for klass in reversed(cls.__mro__):
        declared = klass.__dict__.get('msg_outputs')
        if not isinstance(declared, collections.abc.Mapping):
            continue
        for port, declared_type in declared.items():
            name = _msg_port_name(port)
            try:
                spec = _msg_types.port_spec(declared_type)
            except TypeError as error:
                raise TypeError("%s.msg_outputs: the type of the message port '%s': %s" % (
                    klass.__name__, name, error)) from None
            if spec is None:
                types.pop(name, None)
            else:
                types[name] = spec
    return types


########################################################################
# The guts that make this into a gr block
########################################################################


class gateway_block(object):

    #: Names of the output message ports of the block, declared on the class:
    #:
    #:     class beacon(gr.sync_block):
    #:         msg_outputs = ["out"]
    #:
    #: They are registered when the block is constructed, in place of a call
    #: of message_port_register_out() for each in __init__(). A class has the
    #: ports of its base classes and its own. See publish().
    #:
    #: A mapping in place of the list gives the ports types:
    #:
    #:     class detector(gr.sync_block):
    #:         msg_outputs = {"detections": dict, "status": str}
    #:
    #: publish() then checks what is sent, and msg_connect() what the port is
    #: connected to. The types are those of gr.msg_handler(); typing.Any is
    #: a port of unknown type, as the ports named in a list are. A class
    #: that names a port of a base class in a mapping gives it a new type;
    #: named in a list, the port keeps the type it has.
    msg_outputs = ()

    def __init__(self, name, in_sig, out_sig, block_type):
        self._decim = 1
        self._interp = 1
        self._block_type = block_type

        # Normalize the many Python ways of saying 'nothing' to '()'
        in_sig = in_sig or ()
        out_sig = out_sig or ()

        # Backward compatibility: array of type strings -> py_io_signature
        if type(in_sig) is py_io_signature:
            self.__in_sig = in_sig
        else:
            self.__in_sig = py_io_signature(len(in_sig), len(in_sig), in_sig)
        if type(out_sig) is py_io_signature:
            self.__out_sig = out_sig
        else:
            self.__out_sig = py_io_signature(
                len(out_sig), len(out_sig), out_sig)

        self.gateway = block_gateway(
            self, name, self.__in_sig.gr_io_signature(), self.__out_sig.gr_io_signature())

        self.msg_handlers = {}

        # The handlers declared with @msg_handler and @pdu_handler. C++ looks
        # the handler up by name on this object, as for set_msg_handler().
        for port, name, mode, function in _msg_handler_table(type(self)):
            port_id = pmt.intern(port)
            spec = None
            if mode is not None:
                # what the annotations of the handler say of the messages
                spec, port_type = _handler_types(function, mode, type(self))
                if spec is not None and spec.raw:
                    mode = spec = None
                if port_type is not None:
                    _msg_types.set_port_type(self, 'input', port, port_type)
            self.gateway.message_port_register_in(port_id)
            if mode is None:
                self.gateway.set_msg_handler_pybind(port_id, name)
                self.msg_handlers[port_id] = getattr(self, name)
            else:
                # What C++ calls is a function that converts the message and
                # calls the method. It is an attribute of this object under
                # a name no method can have.
                handler = _converting_handler(self, port, name, mode, spec)
                setattr(self, handler.__name__, handler)
                self.gateway.set_msg_handler_pybind(port_id, handler.__name__)
                self.msg_handlers[port_id] = handler

        # The output message ports declared on the class with msg_outputs
        declared = _declared_msg_outputs(type(self))
        if declared:
            for port in declared:
                self.gateway.message_port_register_out(port)
            # those that __init__() of a derived class may register once more
            self._msg_outputs_declared = set(declared)
            for port, spec in _declared_msg_output_types(type(self)).items():
                _msg_types.set_port_type(self, 'output', port, spec)

    def __getattr__(self, name):
        """
        Pass-through member requests to the C++ object.
        """
        if not hasattr(self, "gateway"):
            raise RuntimeError(
                "{0}: invalid state -- did you forget to call {0}.__init__ in "
                "a derived class?".format(self.__class__.__name__))
        return getattr(self.gateway, name)

    def to_basic_block(self):
        """
        Makes this block connectable by hier/top block python
        """
        return self.gateway.to_basic_block()

    def fixed_rate_noutput_to_ninput(self, noutput_items):
        return int((noutput_items * self._decim / self._interp) + self.gateway.history() - 1)

    def handle_forecast(self, noutput_items, ninputs):
        """
        This is the handler function for forecast calls from
        block_gateway in c++ across pybind11 wrappers
        """
        return self.forecast(noutput_items, ninputs)

        # return ninput_items_required

    def forecast(self, noutput_items, ninputs):
        """
        forecast is only called from a general block
        this is the default implementation
        """
        ninput_items_required = [0] * ninputs
        for i in range(ninputs):
            ninput_items_required[i] = noutput_items + \
                self.gateway.history() - 1

        return ninput_items_required

    def handle_general_work(self, noutput_items,
                            ninput_items,
                            input_items,
                            output_items):

        ninputs = len(input_items)
        noutputs = len(output_items)
        in_types = self.in_sig().port_types(ninputs)
        out_types = self.out_sig().port_types(noutputs)

        ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [
            ctypes.py_object, ctypes.c_char_p]

        if self._block_type != gr.GW_BLOCK_GENERAL:
            ii = [pointer_to_ndarray(
                ctypes.pythonapi.PyCapsule_GetPointer(input_items[i], None),
                in_types[i],
                self.fixed_rate_noutput_to_ninput(noutput_items)
            ) for i in range(ninputs)]
        else:
            ii = [pointer_to_ndarray(
                ctypes.pythonapi.PyCapsule_GetPointer(input_items[i], None),
                in_types[i],
                ninput_items[i]
            ) for i in range(ninputs)]

        oo = [pointer_to_ndarray(
            ctypes.pythonapi.PyCapsule_GetPointer(output_items[i], None),
            out_types[i],
            noutput_items
        ) for i in range(noutputs)]

        if self._block_type != gr.GW_BLOCK_GENERAL:
            r = self.work(ii, oo)
            self.consume_items(r)
        else:
            r = self.general_work(ii, oo)

        return r

    def general_work(self, *args, **kwargs):
        """general work to be overloaded in a derived class"""
        raise NotImplementedError("general work not implemented")

    def work(self, *args, **kwargs):
        """work to be overloaded in a derived class"""
        raise NotImplementedError("work not implemented")

    def start(self):
        return True

    def stop(self):
        return True

    def in_sig(self):
        return self.__in_sig

    def out_sig(self):
        return self.__out_sig

    def set_msg_handler(self, which_port, handler_function):
        """
        Have handler_function called with every message that arrives at
        the input message port which_port: a symbol PMT, or its name as a str.
        """
        if isinstance(which_port, str):
            which_port = pmt.intern(which_port)
        self.gateway.set_msg_handler_pybind(
            which_port, handler_function.__name__)
        # Save handler object in class so it's not garbage collected
        self.msg_handlers[which_port] = handler_function

    def message_port_register_out(self, *args, **kwargs):
        """
        Register an output message port: a symbol PMT, or its name as a str.

        A port that the class declares in msg_outputs is registered already.
        Registering it here as well, as blocks did before they declared their
        ports, is accepted once and does nothing; any other call is that of
        the C++ block.

        With type, the port is given a type, as by a mapping in msg_outputs:

            self.message_port_register_out("status", type=str)

        publish() then checks what is sent. The types are those of
        gr.msg_handler(); typing.Any is an unknown type, as without type,
        and None is the type of the null PMT. A TypeError for what is no
        such type is raised before the port is registered. For a port that
        msg_outputs declares, this sets or replaces its type.
        """
        if 'type' in kwargs:
            kwargs = dict(kwargs)
            spec = _msg_types.port_spec(kwargs.pop('type'))
            name = _msg_port_name(args[0] if args else kwargs.get('port_id'))
            result = self.message_port_register_out(*args, **kwargs)
            if name is not None:
                _msg_types.set_port_type(self, 'output', name, spec)
            return result
        declared = self.__dict__.get('_msg_outputs_declared')
        if declared and len(args) + len(kwargs) == 1:
            port = args[0] if args else kwargs.get('port_id')
            name = _msg_port_name(port)
            if name in declared:
                declared.discard(name)
                return None
        return self.gateway.message_port_register_out(*args, **kwargs)

    def publish(self, port, value):
        """
        Send a message from an output message port of this block.

            class beacon(gr.sync_block):
                msg_outputs = ["out"]

                def work(self, input_items, output_items):
                    self.publish("out", {"count": 3})

        Args:

        port (str): name of the output message port; a symbol PMT is accepted
        as well. The port has to be registered: declared in msg_outputs of
        the class, or registered with message_port_register_out().

        value: the message. A PMT is sent as it is; any other value is
        converted with pmt.to_pmt(). None is not converted: write
        pmt.PMT_NIL for the null PMT.

        This is message_port_pub() with errors that say more: a TypeError for
        a port that is no name and for a value that can't be converted, and a
        RuntimeError that names the port and lists the registered ones for a
        port that is not registered.

        If the port has a type, declared with a mapping in msg_outputs or
        with message_port_register_out(port, type=...), the value is checked
        before it is converted:

            class detector(gr.sync_block):
                msg_outputs = {"detections": dict, "status": str}
                ...
                    self.publish("status", 3)

        raises a gr.MessageTypeError, a TypeError, and sends nothing:

            publish(): detector, message port 'status': expected str,
            received int (3)

        A value that is a PMT already is checked as it will be where it
        arrives, by converting it, which costs what the conversion costs;
        message_port_pub() checks nothing. On a port that has the type None
        or an Optional type, None is sent as the null PMT. A port without
        type costs what it did.

        It is not related to gr.pubsub, which has a publish() of its own.
        """
        name = _msg_port_name(port)
        if name is None:
            raise TypeError("publish(): the port must be a str or a symbol PMT, not %s: %r" % (
                type(port).__name__, port))
        types = self.__dict__.get('_msg_output_types')
        if types:
            spec = types.get(name)
            if spec is not None:
                try:
                    if isinstance(value, pmt.pmt_base):
                        spec.from_pmt(value)
                    else:
                        value = spec.encode(value)
                except _msg_types.MessageTypeError as error:
                    raise error.with_context("publish(): %s, message port '%s': " % (
                        self.gateway.name(), name)) from error.__cause__
                except ValueError:
                    # a PMT without Python counterpart
                    raise _msg_types.MessageTypeError(
                        spec.text, _msg_types.describe_value(value),
                        context="publish(): %s, message port '%s': " % (self.gateway.name(), name)) from None
        if not isinstance(value, pmt.pmt_base):
            if value is None:
                raise TypeError("publish(): None is not a message; use pmt.PMT_NIL for the null PMT")
            try:
                value = pmt.to_pmt(value)
            except (ValueError, TypeError, OverflowError) as e:
                raise TypeError("publish(): can't convert the %s for port '%s' to a PMT: %s" % (
                    type(value).__name__, name, e)) from None
        try:
            self.gateway.message_port_pub(port, value)
        except RuntimeError:
            ports = self.gateway.message_ports_out()
            registered = sorted(pmt.symbol_to_string(pmt.vector_ref(ports, i)) for i in range(pmt.length(ports)))
            if name in registered:
                raise
            raise RuntimeError(
                "publish(): %s has no output message port '%s'; registered output message ports: %s. "
                "Declare it in msg_outputs of the class or call message_port_register_out()" % (
                    self.gateway.name(), name,
                    ', '.join("'%s'" % p for p in registered) or 'none')) from None

    # TODO: Make gateway_block have an is-a instead of has-a relationship
    #  That way we don't have to wrap all these functions

    # def message_port_register_in(self, port_id):
    #     return self.gateway.message_port_register_in(port_id)

    # def message_port_register_out(self, port_id):
    #     return self.gateway.message_port_register_out(port_id)

    # def consume_each(self, how_many_items):
    #     return self.gateway.consume_each( how_many_items)

    # def consume(self, which_input, how_many_items):
    #     return self.gateway.consume(which_input, how_many_items)

    # def produce(self, which_output, how_many_items):
    #     return self.gateway.produce(which_output, how_many_items)


########################################################################
# Wrappers for the user to inherit from
########################################################################
class basic_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.
    """

    def __init__(self, name, in_sig, out_sig):
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL
                               )

    def consume_items(self, nitems):
        pass


class sync_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.
    """

    def __init__(self, name, in_sig, out_sig):
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_SYNC
                               )
        self._decim = 1
        self._interp = 1

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(nitems)


class decim_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.
    """

    def __init__(self, name, in_sig, out_sig, decim):
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM
                               )
        self._decim = decim
        self._interp = 1
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(int(nitems * self._decim))

    def forecast(self, noutput_items, ninputs):
        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]


class interp_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.
    """

    def __init__(self, name, in_sig, out_sig, interp):
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM
                               )
        self._decim = 1
        self._interp = interp
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(int(nitems / self._interp))

    def forecast(self, noutput_items, ninputs):
        # print("{},{},{}".format(noutput_items, ninputs, [self.fixed_rate_noutput_to_ninput(noutput_items)  for ii in range(ninputs)]))

        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]
