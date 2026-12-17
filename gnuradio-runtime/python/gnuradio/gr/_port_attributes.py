#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Message ports declared as attributes of the class of a block:
gr.MessageIn and gr.MessageOut.

    class tuner(gr.msg_block):
        freq = gr.MessageIn(float)
        status = gr.MessageOut(str)

        @freq.handler
        def set_freq(self, freq):
            self.status.publish("locked")

    tb.msg_connect(controller.freq, tuner.freq)

This is a second way to say what gr.msg_handler() and msg_outputs say,
and it ends in the same place: the base class of the block registers the
ports and notes their types, publish() and the handlers check the
messages, gr.message_ports() lists the ports, and msg_connect() compares
the types. What it adds is an object for each port, which is what a type
checker needs: the attribute of a block is a gr.message_port that knows
the type of its messages, gr.MessageOut[str] to mypy, so that a wrong
publish() and a msg_connect() of two ports of different types are
reported before the program runs.

A controller and a tuner, connected by their ports:

    >>> from gnuradio import gr_unittest
    >>> class controller(gr.msg_block):
    ...     freq = gr.MessageOut(float)
    >>> class tuner(gr.msg_block):
    ...     freq = gr.MessageIn(float)
    ...     status = gr.MessageOut(str)
    ...     tuned = None
    ...     @freq.handler
    ...     def set_freq(self, freq):
    ...         self.tuned = freq
    ...         self.status.publish("locked")
    >>> ctl, tun = controller(), tuner()
    >>> tun.freq
    <gr.message_port input 'freq' of tuner 'tuner': float>
    >>> tun.freq == gr.message_ports(tun).inputs["freq"]
    True
    >>> tb = gr.top_block()
    >>> tb.msg_connect(ctl.freq, tun.freq)
    >>> tb.start()
    >>> ctl.freq.publish(915e6)
    >>> while tun.tuned is None:
    ...     time.sleep(0.01)
    >>> tb.stop()
    >>> tb.wait()
    >>> tun.tuned
    915000000.0
    >>> tb.msg_connect(tun.status, tun.freq)        # doctest: +NORMALIZE_WHITESPACE
    Traceback (most recent call last):
        ...
    gnuradio.gr._msg_types.MessageTypeError: msg_connect: the message port 'status' of
    tuner 'tuner' sends str, and the message port 'freq' of tuner 'tuner' takes float
"""

import typing as _typing

import pmt as _pmt

from . import _msg_types
from ._msg_types import message_port as _message_port

__all__ = ['MessageIn', 'MessageOut']

_T = _typing.TypeVar('_T')
_T_contra = _typing.TypeVar('_T_contra', contravariant=True)
_S = _typing.TypeVar('_S')
_R = _typing.TypeVar('_R')

#: the attribute of a block that holds its port objects, by the name of the attribute
_BOUND = '_gr_port_attributes'
#: how gateway.py names the conversion of a handler whose port has a type
_CONVERT_TYPED = 'typed'
_CONVERT_PDU = 'pdu'


class _port_attribute(_message_port):
    """
    What gr.MessageIn and gr.MessageOut have in common. One object is the
    declaration, in the class: a descriptor without block. The attribute
    of a block is another object of the same class, with the block.
    """
    __slots__ = ('_attribute', '_owner', '_handlers', '_compiled')

    _DIRECTION = ''

    def __init__(self, declared_type=_typing.Any, name=None):
        what = "gr.%s()" % type(self).__name__
        if isinstance(declared_type, str):
            raise TypeError("%s: the argument is the type of the messages, not the name of the port (%r). The port "
                            "has the name of the attribute; for another one write %s(type, name=%r)" % (
                                what, declared_type, what[:-2], declared_type))
        if name is not None and not isinstance(name, str):
            raise TypeError("%s: the name of the port must be a str, not %s" % (what, type(name).__name__))
        if name == '':
            raise ValueError("%s: the name of the port is empty" % what)
        try:
            compiled = _msg_types.compile_type(declared_type)
        except TypeError as error:
            raise TypeError("%s: %s" % (what, error)) from None
        _message_port.__init__(self, None, self._DIRECTION, name, None if compiled.unknown else compiled)
        self._compiled = compiled
        self._attribute = None
        self._owner = None
        self._handlers = []

    def __set_name__(self, owner, attribute):
        """
        Called by Python when the class is made: the port gets the name of
        the attribute, unless it was given one with name=.
        """
        if self._attribute is not None:
            return      # the same object under a second name: the first one counts
        self._attribute = attribute
        self._owner = owner.__name__
        if self._name is None:
            self._name = attribute
        for function in self._handlers:
            self._stamp(function)

    def __get__(self, obj, objtype=None):
        """
        The port of a block: a gr.message_port, of this class, whose block
        is obj. On the class it is the declaration itself.
        """
        if obj is None:
            return self
        try:
            return obj.__dict__[_BOUND][self._attribute]
        except (KeyError, AttributeError):
            return self._bind(obj)

    def __set__(self, obj, value):
        """
        An AttributeError: the attribute is the port. A block that keeps a
        value under the name of a port has to rename one of the two.
        """
        raise AttributeError(
            "%s.%s is the %s message port '%s' and can't be set. Keep the value under another name, or give the "
            "port's attribute another name: %s_port = gr.%s(..., name='%s')" % (
                type(obj).__name__, self._attribute, self._direction, self._name, self._attribute,
                type(self).__name__, self._name))

    def _bind(self, obj):
        port = type(self).__new__(type(self))
        _message_port.__init__(port, obj, self._direction, self._name, self._spec)
        port._compiled = self._compiled
        port._attribute = self._attribute
        port._owner = self._owner
        port._handlers = ()
        attributes = getattr(obj, '__dict__', None)
        if attributes is not None and self._attribute is not None:
            attributes.setdefault(_BOUND, {})[self._attribute] = port
        return port

    def _declaration_text(self):
        # "gr.MessageIn 'freq' of the class tuner"
        text = "gr.%s" % type(self).__name__
        if self._name is not None:
            text += " '%s'" % self._name
        if self._owner is not None:
            text += " of the class %s" % self._owner
        return text

    def _need_block(self, what):
        if self._block is None:
            raise TypeError("%s: %s is the declaration of a port in a class; the port is the attribute of a block, "
                            "block.%s" % (what, self._declaration_text(), self._attribute or 'port'))

    def __repr__(self):
        """ As a gr.message_port for the port of a block; the declaration says that it is one. """
        if self._block is not None:
            return _message_port.__repr__(self)
        return '<%s: %s>' % (self._declaration_text(), self._type_text())

    def __eq__(self, other):
        """ The port of a block: as gr.message_port. A declaration is equal to itself only. """
        if self._block is None or getattr(other, '_block', self) is None:
            return self is other
        return _message_port.__eq__(self, other)

    def __hash__(self):
        """ As ==. """
        if self._block is None:
            return id(self)
        return _message_port.__hash__(self)


class MessageOut(_port_attribute, _typing.Generic[_T]):
    """
    An output message port of a Python block, declared as an attribute of
    its class:

        class tuner(gr.sync_block):
            status = gr.MessageOut(str)
            ...
                self.status.publish("locked")

    Args:

    type: the type of the messages, one of those of gr.msg_handler():
    float, str, dict, gr.Array[numpy.float32], gr.PDU[numpy.uint8], a
    class made with gr.message_class, typing.Optional[...] and so on. Left
    out, or typing.Any, the type is unknown and nothing is checked.

    name (str, keyword only): the name of the port, if it is not that of
    the attribute: out = gr.MessageOut(str, name="status-out").

    The port is registered when the block is constructed, as one named in
    msg_outputs is, and it is the same port: self.publish("status", ...)
    and tb.msg_connect(blk, "status", ...) work as well.

    - blk.status is a gr.message_port with block, name, direction and
      type, equal to gr.message_ports(blk).outputs["status"]. It has
      publish(value), and msg_connect() and msg_disconnect() take it:
      tb.msg_connect(tun.status, display.text).
    - tuner.status, on the class, is the declaration.
    - A subclass has the ports of its bases and may declare a port anew,
      with another type.
    - A port may be named in msg_outputs as well, if the two agree: a
      mapping that gives it another type is a TypeError when the class is
      defined.
    - The attribute can't be set, and can't have the name of something
      that every block has (name, start, outputs, publish, ...): a
      TypeError when the class is defined says so.
    - It works in every kind of Python block, and in a hier block written
      in Python, where it is a port registered with
      message_port_register_hier_out().
    - For a type checker the class is generic: gr.MessageOut(str) is a
      gr.MessageOut[str], publish() takes a str, and msg_connect() wants
      a gr.MessageIn of a type that takes a str. A type that is no class
      (None, typing.Optional[float], gr.Array[...]) is not inferred from
      the argument, and the port is a gr.MessageOut[typing.Any], which is
      not checked. Annotate the attribute to say it:
      level: "gr.MessageOut[typing.Optional[float]]" = gr.MessageOut(typing.Optional[float]).

        >>> class tuner(gr.msg_block):
        ...     status = gr.MessageOut(str)
        ...     level = gr.MessageOut(float, name="level-dB")
        >>> tuner.status
        <gr.MessageOut 'status' of the class tuner: str>
        >>> tun = tuner()
        >>> gr.message_ports(tun).outputs.names()
        ('level-dB', 'status')
        >>> tun.status, tun.level.name
        (<gr.message_port output 'status' of tuner 'tuner': str>, 'level-dB')
        >>> tun.status.block is tun, tun.status.direction, tun.status.type
        (True, 'output', <class 'str'>)
        >>> tun.status.publish("locked")
        >>> tun.publish("status", "locked")
        >>> tun.status.publish(3)
        Traceback (most recent call last):
            ...
        gnuradio.gr._msg_types.MessageTypeError: publish(): tuner, message port 'status': expected str, received int (3)
    """
    __slots__ = ()
    _DIRECTION = 'output'

    @_typing.overload
    def __init__(self, type: '_typing.Type[_T]', *, name: _typing.Optional[str] = ...) -> None:
        ...

    @_typing.overload
    def __init__(self: 'MessageOut[_typing.Any]', type: _typing.Any = ..., *,
                 name: _typing.Optional[str] = ...) -> None:
        ...

    def __init__(self, type=_typing.Any, *, name=None):
        """
        type: the type of the messages, typing.Any for unknown. name: the
        name of the port; that of the attribute if left out. A TypeError
        for what is no type of messages.
        """
        _port_attribute.__init__(self, type, name)

    def __get__(self, obj: _typing.Any, objtype: _typing.Any = None) -> 'MessageOut[_T]':
        """ The port of the block obj; the declaration on the class. """
        return _port_attribute.__get__(self, obj, objtype)

    def publish(self, value: '_typing.Union[_T, _pmt.pmt_base]') -> None:
        """
        Send a message from this port: block.publish(name, value), which
        checks the value against the type of the port and converts it.

            >>> class beacon(gr.msg_block):
            ...     out = gr.MessageOut(dict)
            >>> blk = beacon()
            >>> blk.out.publish({"count": 3})       # nothing is connected: no one gets it
            >>> beacon.out.publish({"count": 3})    # doctest: +NORMALIZE_WHITESPACE
            Traceback (most recent call last):
                ...
            TypeError: publish(): gr.MessageOut 'out' of the class beacon is the declaration of a port
            in a class; the port is the attribute of a block, block.out
        """
        block = self._block
        if block is None:
            self._need_block("publish()")
        try:
            publish = block.publish
        except AttributeError:
            raise TypeError("publish(): the %s is the port of a hier block, which sends no messages itself: "
                            "they come from the blocks inside" % self._port_text()) from None
        publish(self._name, value)


class MessageIn(_port_attribute, _typing.Generic[_T_contra]):
    """
    An input message port of a Python block, declared as an attribute of
    its class, and the decorator for its handler:

        class tuner(gr.sync_block):
            freq = gr.MessageIn(float)

            @freq.handler
            def set_freq(self, freq):       # a float
                self.freq_hz = freq

    Args:

    type: the type of the messages, one of those of gr.msg_handler().
    The handler gets each message as a Python value of that type, checked;
    one of another type raises a gr.MessageTypeError and the handler is
    not called. Left out, or typing.Any, the type is unknown: the handler
    gets what pmt.to_python() makes of the message. With pmt.pmt_base it
    gets the PMT.

    name (str, keyword only): the name of the port, if it is not that of
    the attribute: in_ = gr.MessageIn(float, name="in").

    The port is registered and the handler set when the block is
    constructed, as for gr.msg_handler(), and it is the same port:
    tb.msg_connect(src, "out", blk, "freq") works as well.

    - blk.freq is a gr.message_port with block, name, direction and type,
      equal to gr.message_ports(blk).inputs["freq"]; msg_connect() and
      msg_disconnect() take it: tb.msg_connect(ctl.freq, tun.freq).
    - The handler is the method decorated with @freq.handler, in the
      class body below the port. The type is that of the port: the method
      needs no annotation, and one that names another type is a TypeError.
      A port has one handler; a method may handle several ports, with one
      decorator for each. A port without handler is registered, and a
      handler can be set for it with set_msg_handler().
    - Handlers are inherited and overridden as those of gr.msg_handler().
      A subclass may declare the port anew, with another type, which the
      inherited handler then gets.
    - @gr.msg_handler("freq") may name the port as well, in place of
      @freq.handler: its annotation then has to agree with the type of
      the port, or a TypeError is raised when the class is defined.
    - The attribute can't be set, and can't have the name of something
      that every block has: see gr.MessageOut.
    - It works in every kind of Python block. In a hier block written in
      Python it is a port registered with message_port_register_hier_in()
      and has no handler: connect it to a block inside,
      self.msg_connect(self.freq, self.tuner.freq).
    - For a type checker the class is generic: gr.MessageIn(float) is a
      gr.MessageIn[float], see gr.MessageOut.

        >>> from gnuradio import gr_unittest
        >>> class tuner(gr.msg_block):
        ...     freq = gr.MessageIn(float)
        ...     gain = gr.MessageIn(name="gain-dB")
        ...     tuned = gr.MessageOut(float)
        ...     @freq.handler
        ...     def set_freq(self, freq):
        ...         self.tuned.publish(freq / 1e6)
        >>> tuner.freq
        <gr.MessageIn 'freq' of the class tuner: float>
        >>> tun = tuner()
        >>> gr.message_ports(tun).inputs.names()
        ('freq', 'gain-dB', 'system')
        >>> tun.freq
        <gr.message_port input 'freq' of tuner 'tuner': float>
        >>> tun.gain
        <gr.message_port input 'gain-dB' of tuner 'tuner': unknown>
        >>> gr_unittest.run_block(tun, messages={"freq": [915e6, 2400000000]}).messages
        {'tuned': [915, 2400]}
        >>> gr_unittest.run_block(tuner(), messages={"freq": ["fast"]})     # doctest: +ELLIPSIS +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        gnuradio.gr._msg_types.MessageTypeError: tuner(...): message port 'freq', handler set_freq:
        expected float, received str ('fast')
    """
    __slots__ = ()
    _DIRECTION = 'input'

    @_typing.overload
    def __init__(self, type: '_typing.Type[_T_contra]', *, name: _typing.Optional[str] = ...) -> None:
        ...

    @_typing.overload
    def __init__(self: 'MessageIn[_typing.Any]', type: _typing.Any = ..., *,
                 name: _typing.Optional[str] = ...) -> None:
        ...

    def __init__(self, type=_typing.Any, *, name=None):
        """
        type: the type of the messages, typing.Any for unknown. name: the
        name of the port; that of the attribute if left out. A TypeError
        for what is no type of messages.
        """
        _port_attribute.__init__(self, type, name)

    def __get__(self, obj: _typing.Any, objtype: _typing.Any = None) -> 'MessageIn[_T_contra]':
        """ The port of the block obj; the declaration on the class. """
        return _port_attribute.__get__(self, obj, objtype)

    def handler(self, function: '_typing.Callable[[_S, _T_contra], _R]') -> '_typing.Callable[[_S, _T_contra], _R]':
        """
        Decorator: make a method of the block the handler of this port.

            freq = gr.MessageIn(float)

            @freq.handler
            def set_freq(self, freq):
                ...

        It is written in the body of the class, below the port. The
        method is left as it is and can be called directly. A subclass
        that has another method handle a port of its base class writes
        @base.freq.handler.

        Raises TypeError if what is decorated is no function, if its
        parameter is annotated with another type than that of the port,
        and for the port of a block, blk.freq.handler: handlers belong to
        the class. For a block that exists, use set_msg_handler().

            >>> from gnuradio import gr_unittest
            >>> class counter(gr.msg_block):
            ...     up = gr.MessageIn(int)
            ...     down = gr.MessageIn(int)
            ...     count = 0
            ...     @up.handler
            ...     def on_up(self, n):
            ...         self.count += n
            ...     @down.handler
            ...     def on_down(self, n: int):
            ...         self.count -= n
            >>> blk = counter()
            >>> result = gr_unittest.run_block(blk, messages={"up": [5, 2], "down": [3]})
            >>> blk.count
            4
        """
        if self._block is not None:
            raise TypeError("%s.handler: a handler is declared in the class of the block, with the port: "
                            "@%s.handler above a method. For a block that exists use set_msg_handler()" % (
                                self._attribute, self._attribute))
        if not callable(function) or isinstance(function, type):
            raise TypeError("%s.handler must decorate a method, not %s" % (
                self._declaration_text(), type(function).__name__))
        annotation, = _msg_types.annotations(function)
        if annotation is not _msg_types.EMPTY and not isinstance(annotation, str):
            # one that is a str can't be looked up before the class is complete: when a block is made
            self._check_annotation(function, _msg_types.handler_spec(function)[0])
        _check_not_pdu(function, self)
        self._handlers.append(function)
        if self._name is not None:
            self._stamp(function)
        return function

    def _check_annotation(self, function, annotated):
        """ TypeError if the spec of the annotation of a handler is not that of this port """
        if annotated is None or _same_type(annotated, self._compiled):
            return
        raise TypeError(
            "%s: the handler %s is annotated with %s, and the port is declared with %s. The type of the port "
            "is the one that counts: leave the annotation out, or make the two the same" % (
                self._declaration_text(), _msg_types._function_name(function), _spec_text(annotated),
                _spec_text(self._compiled)))

    def _stamp(self, function):
        """ Note on a handler that it handles this port, as gr.msg_handler() does """
        name = self._name
        ports = getattr(function, '__gr_msg_ports__', ())
        modes = dict(getattr(function, '__gr_msg_convert__', {}))
        function.__gr_msg_ports__ = (name,) + tuple(port for port in ports if port != name)
        modes[name] = _CONVERT_TYPED
        function.__gr_msg_convert__ = modes
        declared = dict(getattr(function, '__gr_msg_attributes__', {}))
        declared[name] = self
        function.__gr_msg_attributes__ = declared


def _check_not_pdu(function, attribute):
    """ ValueError if function, a handler of the gr.MessageIn attribute, is a gr.pdu_handler() as well """
    modes = getattr(function, '__gr_msg_convert__', {})
    if any(mode == _CONVERT_PDU for mode in modes.values()):
        raise ValueError(
            "%s: a method can't be both a pdu_handler and the handler of %s, as the two are called with "
            "different arguments" % (_msg_types._function_name(function), attribute._declaration_text()))


def _spec_text(spec):
    """ The type of a spec in a few words, also if it is the PMT itself """
    return 'pmt.pmt_base' if spec.raw else spec.text


def _same_type(one, other):
    """ Whether two specs of _msg_types, or None for unknown, are declarations of the same type """
    if one is None or other is None:
        return one is other
    if one is other:
        return True
    if one.unknown or other.unknown:
        return one.unknown and other.unknown and one.raw == other.raw
    try:
        return bool(one.declared == other.declared)
    except Exception:
        return False


def declared(cls):
    """
    The ports that cls and its bases declare with attributes: a pair of
    dicts (inputs, outputs) of the declarations by the name of the port.
    The attribute of a class hides that of its bases.
    """
    inputs, outputs = {}, {}
    seen = set()
    for klass in getattr(cls, '__mro__', ()):
        for attribute, value in vars(klass).items():
            if attribute in seen:
                continue
            seen.add(attribute)
            if isinstance(value, _port_attribute) and value._name is not None:
                (inputs if value._direction == 'input' else outputs).setdefault(value._name, value)
    return inputs, outputs


def check_names(cls, *bases):
    """
    Raise TypeError if a port that cls itself declares is an attribute
    with the name of something that the bases of cls or the classes bases
    have: the port would hide it.
    """
    for attribute, value in vars(cls).items():
        if not isinstance(value, _port_attribute):
            continue
        hidden = None
        for klass in cls.__mro__[1:]:
            if klass is not object and attribute in vars(klass):
                if not isinstance(vars(klass)[attribute], _port_attribute):
                    hidden = klass
                break
        for klass in bases:
            if hidden is None and hasattr(klass, attribute):
                hidden = klass
        if hidden is not None:
            raise TypeError(
                "%s.%s = gr.%s(...): the block has an attribute '%s' already (%s.%s), which the port would "
                "hide. Give the attribute another name and the port this one: %s_port = gr.%s(..., name='%s')" % (
                    cls.__name__, attribute, type(value).__name__, attribute, hidden.__name__, attribute,
                    attribute, type(value).__name__, value._name))


def endpoints(parent, what, src, srcport, dst, dstport):
    """
    The arguments of msg_connect() or msg_disconnect() (what) of parent,
    with each port object replaced by the endpoint (block, name) it
    stands for. Raises TypeError and ValueError for port objects that
    can't be connected in this way.
    """
    points = (src, srcport, dst, dstport)
    if not any(isinstance(point, _message_port) for point in points):
        return points
    if dst is not None or dstport is not None:
        raise TypeError(
            "%s: a message port object stands for a block and its port: write %s(output, input), where each is "
            "a port object or a (block, port) pair, not %s" % (
                what, what, ', '.join(_point_text(point) for point in points)))
    for point in (src, srcport):
        if isinstance(point, _port_attribute):
            point._need_block(what)
    # a connection goes from an output to an input; inside of a hier block from
    # its own input, and to its own output
    wrong = [isinstance(point, _message_port) and
             (point.direction == wanted) == (point.block is parent)
             for point, wanted in ((src, 'output'), (srcport, 'input'))]
    if any(wrong):
        if all(wrong) and src.block is not parent and srcport.block is not parent:
            hint = "they are in the wrong order: write %s(output, input)" % what
        elif wrong[0]:
            hint = "the first is %s" % (
                "the output of the hier block itself, which messages leave by" if src.block is parent else
                "an input and can't send")
        else:
            hint = "the second is %s" % (
                "the input of the hier block itself, which messages come in by" if srcport.block is parent else
                "an output and can't receive")
        raise ValueError("%s: a connection goes from an output message port to an input message port, and "
                         "these are %s and %s: %s" % (what, _point_text(src), _point_text(srcport), hint))
    return tuple((point.block, point.name) if isinstance(point, _message_port) else point
                 for point in (src, srcport)) + (None, None)


def _point_text(point):
    if isinstance(point, _message_port):
        if point.block is None:
            return point._declaration_text()
        return "the %s" % point._port_text()
    if isinstance(point, (str, _pmt.pmt_base)):
        return repr(point) if isinstance(point, str) else str(point)
    if isinstance(point, tuple) and len(point) == 2:
        return "(%s, %r)" % (_msg_types._block_text(point[0]), point[1])
    return _msg_types._block_text(point) if point is not None else 'None'
