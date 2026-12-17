#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Decorators that make a block class from a function.

    @gr.sync_function
    def mag_squared(x: np.complex64) -> np.float32:
        return np.abs(x) ** 2

    tb.connect(src, mag_squared(), snk)

The same with a parameter, run on three items by gr_unittest.run_block():

    >>> import numpy
    >>> from gnuradio import gr, gr_unittest
    >>> @gr.sync_function
    ... def scale(x: numpy.float32, *, gain=1.0) -> numpy.float32:
    ...     return gain * x
    >>> blk = scale(gain=2.0)
    >>> blk.name(), blk.input_names(), blk.gain
    ('scale', ('x',), 2.0)
    >>> gr_unittest.run_block(blk, numpy.array([1, 2, 3], dtype=numpy.float32)).tolist()
    [2.0, 4.0, 6.0]

The decorated name is a block class: every call makes a new block. The
function is the work of that block, written as gr.ports describes it
for a method, without self:

Ports: every positional parameter is one input port, the return
annotation gives the output ports (``tuple[A, B]`` for several, none
for a block without outputs). The annotations are item types, as in an
io signature, ``(np.float32, 1024)`` being a port of vectors. The
function gets the numpy views of the input buffers and returns one
array per output port, which is checked (length, item shape, type) and
copied into the output buffer; gr.WORK_DONE instead ends the block.
Instead of returning its items, the function may fill the output
buffers: every keyword-only parameter without a default value is one
output port and receives the buffer, and the function returns the
number of items produced (None for all). See gr.ports for the details
and the errors, which are the same here.

One item per call: with ``per_item=True`` the function is called once
per item instead of once per batch, so for a port of vectors it gets
one vector, not a 2-D array of them, and returns one item::

    @gr.sync_function(per_item=True)
    def peak_bin(x: (np.float32, 1024)) -> np.int32:
        return np.argmax(x)         # x.shape == (1024,)

This is the simple and slow form; on a stream port it means one call
of the function per sample. gr.sync_function, gr.decim_function,
gr.interp_function and gr.sink_function take it; see gr.ports for what
each call gets and returns.

One item per call at the speed of a batch: without per_item the
function already gets the whole batch, arrays of shape (items,) +
item shape, so a function written for that is as fast as it gets, and
nothing more is needed. ``batched=True`` is for a function that is
written for one item, as with per_item=True, and that also works when
its arguments have more leading axes, as numpy.linalg, ``@``,
``numpy.einsum`` with ``...`` and anything using ``axis=-1`` do:

    >>> @gr.sync_function(batched=True)
    ... def solve(a: gr.vector(numpy.complex64, (4, 4)), b: gr.vector(numpy.complex64, 4)
    ...           ) -> gr.vector(numpy.complex64, 4):
    ...     return numpy.linalg.solve(a, b[..., None])[..., 0]      # one matrix, one vector
    >>> a = numpy.array([2 * numpy.eye(4), 4 * numpy.eye(4), 8 * numpy.eye(4)], dtype=numpy.complex64)
    >>> b = numpy.ones((3, 4), dtype=numpy.complex64)
    >>> gr_unittest.run_block(solve(), [a, b]).real.tolist()
    [[0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.25, 0.25], [0.125, 0.125, 0.125, 0.125]]

The block calls such a function once with all items, where
per_item=True calls it once per item. Since a function may accept a
batch and compute something else for it (``x / x.max()``, ``x[::-1]``,
``numpy.sum(x)`` without an axis), the block does not take the
promise on trust:

- It starts with the loop of per_item=True, whose results are the
  output, and calls the function a second time with all the items of
  that call. If the function then raises, returns another shape than
  (items,) + item shape, or other values (floating point values may
  differ by rounding: a relative difference of sqrt(eps) of the output
  type passes), the block stays with the loop for good and says so in
  a RuntimeWarning. The output is that of per_item=True in every case.
- Once a call with at least two items that are not all equal has
  agreed, the block uses the single call from then on. Every 64th call
  it also computes one item of the call alone and compares; a
  difference ends in the loop and the warning as above, for this call
  and all later ones, but the calls since the last check went out as
  they were. A function whose result depends on the batch only for
  some data can therefore produce wrong items for up to 63 calls:
  batched=True remains a promise, the checks catch the usual mistakes.
- The function is called twice for the items of the first calls, and
  must not mind: no side effects.
- ``python -W error::RuntimeWarning`` turns the warning into an
  exception in work, for a test that must not fall back to the loop.

What each call gets and returns is what per_item=True says, with the
leading axis added: a gr.decim_function gets (calls, decim) + item
shape and returns (calls,) + item shape, a gr.interp_function returns
(calls, interp) + item shape, and with window= the function gets
(frames, window) + item shape. gr.sync_function, gr.decim_function
and gr.interp_function take batched; a block needs an output port for
it. Measured per call of work against per_item=True: 13 times faster
for a 4x4 solve and for a 4x4 matrix product with 512 items per call
(1.5 ms and 0.58 ms down to 0.11 ms and 0.044 ms), 50 times for an
einsum matrix-vector product, 10 times for an FFT of 64 with 512
items, but only 1.7 times for an FFT of 1024 with 32 items, where
numpy's own work dominates; each as fast as the default form. The
first calls, which do both, cost 1.1 to 2.3 times a per_item call.

Sliding windows: with ``window=64, hop=16`` the function gets frames
of 64 input items, one every 16 items, and returns one item per frame;
the block looks after the history, the rate and what is consumed::

    @gr.sync_function(window=64, hop=16)
    def frame_energy(x: np.complex64) -> np.float32:
        return np.sum(np.abs(x) ** 2, axis=-1)      # x.shape == (frames, 64)

gr.sync_function and gr.sink_function take it; see there and gr.ports.

Shapes that depend on a parameter: the length of a gr.vector in an
annotation (or in in_sig and out_sig) may be the name of a parameter
of the block instead of a number. It gets its value when the block is
made, from the arguments and the default values:

    >>> @gr.sync_function
    ... def spectrum(x: gr.vector(numpy.complex64, "n"), *, n=1024) -> gr.vector(numpy.float32, "n"):
    ...     return numpy.abs(numpy.fft.fft(x)) ** 2
    >>> blk = spectrum(n=4096)
    >>> blk.in_sig().port_types(1)[0].shape, blk.out_sig().port_types(1)[0].shape
    ((4096,), (4096,))
    >>> spectrum().in_sig().port_types(1)[0].shape
    (1024,)

A size that is computed from parameters is a function of them, whose
parameters are filled in by name (a function and not a string such as
"n // 2 + 1": nothing is parsed or evaluated, any Python can be used,
and an error points at the user's own code):

    >>> @gr.sync_function
    ... def half_spectrum(x: gr.vector(numpy.float32, "n"), *, n=1024
    ...                   ) -> gr.vector(numpy.complex64, lambda n: n // 2 + 1):
    ...     return numpy.fft.rfft(x)
    >>> half_spectrum(n=8).out_sig().port_types(1)[0].shape
    (5,)
    >>> half_spectrum(n=0)
    Traceback (most recent call last):
        ...
    ValueError: half_spectrum(): parameter 'x' (gr.vector(float32, 'n')): n=0 is less than 1; it must be an \
integer of at least 1

The same for the dimensions of a matrix, here in a function that is
written for one item and called with whole batches:

    >>> @gr.sync_function(batched=True)
    ... def solve_n(a: gr.matrix(numpy.complex64, "n", "n"), b: gr.vector(numpy.complex64, "n"), *, n=4
    ...             ) -> gr.vector(numpy.complex64, "n"):
    ...     return numpy.linalg.solve(a, b[..., None])[..., 0]
    >>> gr.stream_ports(solve_n(n=2))[0]
    (<gr.stream_port input 0 'a' of solve_n 'solve_n': complex64 x (2, 2)>, <gr.stream_port input 1 'b' of \
solve_n 'solve_n': complex64 x 2>)
    >>> a = numpy.array([2 * numpy.eye(2), 4 * numpy.eye(2), 8 * numpy.eye(2)], dtype=numpy.complex64)
    >>> gr_unittest.run_block(solve_n(n=2), [a, numpy.ones((3, 2), dtype=numpy.complex64)]).real.tolist()
    [[0.5, 0.5], [0.25, 0.25], [0.125, 0.125]]

The rules:

- A name is a keyword-only parameter of the function with a default
  value, that is a parameter of the block. Any other name is a
  TypeError when the function is decorated, and so is a default value
  that gives no valid size: the class itself has the ports of the
  default values (``spectrum.work.__gr_ports__``).
- A function may take several parameters, ``lambda rows, cols: rows *
  cols``; parameters of it that have a default value are left alone.
- A shape may mix numbers, names and functions: gr.vector(numpy.float32,
  ("rows", 4)).
- gr.matrix(dtype, "m", "n") and gr.tensor(dtype, ("c", "n")) take names
  and functions for their dimensions in the same way; the port of the
  block is a gr.matrix or a gr.tensor then.
- The value must be an int of at least 1 when the block is made:
  TypeError for another type, ValueError for a smaller number, both
  naming the port and the parameter.
- ``decim=``, ``interp=``, ``window=`` and ``hop=`` of the decorators
  take a name or a function in the same way:
  ``@gr.decim_function(decim="factor")``.
- The ports and the rate of a block cannot change once it is made. Such
  a parameter can still be assigned as an attribute as long as the
  sizes that depend on it stay the same (``blk.taps = other_taps`` of
  the same length with ``window=lambda taps: len(taps)``); otherwise
  the assignment is an AttributeError.
- Blocks of other sizes than the default are of a subclass of the
  decorated class, one per set of sizes, made when first needed:
  ``isinstance(spectrum(n=64), spectrum)`` holds, ``type(blk) is
  spectrum`` only for the default sizes, and
  ``type(blk).work.__gr_ports__`` has the ports of the block.
- Only function blocks do this. A class that decorates work with
  gr.ports has its ports before its __init__ runs; there the sizes are
  passed as in_sig and out_sig to the __init__ of the base class.

Records: a port annotated with a gr.record (a numpy structured dtype)
carries items with named fields. The function gets a structured array,
``x["i"]`` being the array of one field, and for such an output it
returns a structured array of that record or fills the buffer; see
gr.record.

Explicit signatures: ``in_sig=[...]`` and ``out_sig=[...]`` given to
the decorator are used in place of the annotations of the inputs and
of the outputs, so the function needs none.

Parameters: every keyword-only parameter with a default value is a
parameter of the block. It is set by keyword when the block is made,
can be changed later as an attribute of the block, and is passed to
the function on every call::

    @gr.sync_function
    def scale(x: np.float32, *, gain=1.0) -> np.float32:
        return gain * x

    blk = scale(gain=2.0)
    blk.gain = 3.0      # used from the next call of the function on

Every block class also takes ``name=``, the name of the block, which
is the name of the function otherwise.

State kept between calls: ``state=`` of a decorator is a function (or a
class) that makes the state of one block. It is called once for every
block that is made, and what it returns is handed to the function on
every call as the keyword-only parameter ``state``, for the function
to change in place:

    >>> @gr.sync_function(state=lambda: {"last": 0.0})
    ... def differ(x: numpy.float32, *, state) -> numpy.float32:
    ...     y = numpy.diff(x, prepend=state["last"])
    ...     state["last"] = x[-1]
    ...     return y
    >>> a, b = differ(), differ()
    >>> data = numpy.array([1, 3, 6, 10], dtype=numpy.float32)
    >>> gr_unittest.run_block(a, data).tolist()
    [1.0, 2.0, 3.0, 4.0]
    >>> a.state, b.state
    ({'last': 10.0}, {'last': 0.0})

A source that counts is the same thing:

    >>> @gr.source_function(state=lambda first: {"next": first})
    ... def counter(n, *, first=0, state) -> numpy.int32:
    ...     value = state["next"]
    ...     state["next"] += n
    ...     return numpy.arange(value, value + n, dtype=numpy.int32)
    >>> gr_unittest.run_block(counter(first=5), max_items=4).tolist()
    [5, 6, 7, 8]

The rules:

- state= must be callable: a function, a lambda, or a class such as
  ``dict``, ``list`` or a dataclass with default values. A value (a
  dict, an array) is a TypeError: it would be one object shared by all
  the blocks made from the function, which is what a mutable default
  value or a variable around the function gives, and the mistake this
  is there to prevent.
- The function that makes the state may take parameters of the block
  by name, as a size that is a function does: it is called with the
  values the block was made with, ``state=lambda taps:
  numpy.zeros(len(taps) - 1)``. Its parameters that have a default
  value are left alone; any other name is a TypeError when the
  function is decorated.
- The decorated function must have the keyword-only parameter
  ``state`` without a default value (its annotation, if any, is not
  read). With state= that name is taken: a positional parameter (a
  port) or a parameter of the block called state is a TypeError when
  the function is decorated, and so is a parameter called
  reset_state.
- The state is whatever object was returned, and the function keeps
  things by changing it: ``state["last"] = ...``, ``state[:] = ...``,
  ``state.count += 1``. Assigning to the name state inside the
  function changes nothing, so a state that cannot be changed in
  place (None, a number, a str) is a TypeError when the block is
  made.
- ``blk.state`` is the state of a block, to look at in a test or to
  set. ``blk.reset_state()`` makes a new one, from the present values
  of the parameters, and returns it.
- The state belongs to the block and not to a run: starting the
  flowgraph again, or running the block a second time, goes on with
  the state as it was left. Call reset_state() between the runs if
  each is to start afresh.
- The function is called from the thread of the block, one call at a
  time, so it needs no lock for its state. Reading blk.state from
  another thread while the flowgraph runs sees it between or in the
  middle of calls; assigning blk.state or calling reset_state() takes
  effect at the next call.
- With per_item=True the state is passed to every call, that is for
  every item; with window= once per call with all frames. A
  gr.decim_function, a gr.interp_function, a gr.sink_function and a
  gr.message_function take state= in the same way.
- Not with batched=True (a TypeError): such a function is called a
  second time with the same items while the block checks it, and has
  to give the same result both times.
- ``differ.function(x, state={"last": 0.0})`` calls the function
  itself, for a test without a block.

A dataclass says what is in the state:

    >>> import dataclasses
    >>> @dataclasses.dataclass
    ... class average:
    ...     total: float = 0.0
    ...     count: int = 0
    >>> @gr.sink_function(state=average)
    ... def mean(x: numpy.float32, *, state):
    ...     state.total += float(x.sum())
    ...     state.count += len(x)
    >>> blk = mean()
    >>> gr_unittest.run_block(blk, data)
    >>> blk.state
    average(total=20.0, count=4)

The class: a subclass of gr.sync_block, gr.decim_block or
gr.interp_block (gr.basic_block for gr.message_function) that carries
the name, qualified name, module and docstring of the function. The
function itself stays available as the attribute ``function``, for
calling it directly, as in a test. The ports found are available as
``cls.work.__gr_ports__`` (provisional, see gr.ports).

What a function block cannot do: it has no self, so stream tags,
message ports next to stream ports and history (other than window=)
are not available; state kept between calls only as state= provides
it. Tags on the input are
passed on to the outputs as for any block (at the block's rate), the
function does not see them. Write a class with gr.ports on work for
those. Blocks that are not of a fixed rate are written as a
gr.basic_block with gr.ports on general_work. Only plain functions
(def or lambda) are accepted, not generators or callable objects
(bound methods, functools.partial, instances with __call__): the
state of one of those would be shared by every block made from it.
Copying and pickling of the blocks is not supported, as for any Python
block.
"""

import inspect as _inspect
import sys as _sys
import warnings as _warnings

import numpy as _numpy
import pmt as _pmt

from . import gateway as _gateway
from . import _msg_types

_EMPTY = _inspect.Parameter.empty
_UNSET = _gateway._UNSET
_parameter_vector = _gateway._parameter_vector


class _output_ports(object):
    # A return annotation that gr.ports reads as tuple[A, B]. typing.Tuple
    # does not take what an out_sig may hold (numpy.dtype objects), and
    # tuple[...] needs Python 3.9.
    __origin__ = tuple

    def __init__(self, types):
        self.__args__ = tuple(types)

    def __repr__(self):
        return 'tuple[{}]'.format(', '.join(str(t) for t in self.__args__))


def _plain_function(decorator, fn, usage):
    if _inspect.isclass(fn):
        raise TypeError("{}: {} is a class, not a function. In a class, decorate its work method "
                        "with gr.ports instead".format(decorator, fn.__qualname__))
    if not _inspect.isfunction(fn):
        raise TypeError("{} must decorate a function ({}), not {!r}. State kept between calls belongs "
                        "in a class with gr.ports on work".format(decorator, usage, fn))
    if _inspect.isgeneratorfunction(fn) or _inspect.iscoroutinefunction(fn) or _inspect.isasyncgenfunction(fn):
        raise TypeError("{}: {}() is a generator or async function, which is not supported. State kept "
                        "between calls belongs in a class with gr.ports on work".format(
                            decorator, fn.__qualname__))


def _split_parameters(decorator, fn, state=None):
    """
    Return the parameters of fn as three lists: positional ones,
    keyword-only ones without default, and keyword-only ones with a
    default (the block parameters); annotations evaluated. With state
    (the function given as state= to the decorator) the keyword-only
    parameter 'state' of fn is checked and left out of the lists.
    """
    name = fn.__qualname__
    try:
        if _sys.version_info >= (3, 10):
            sig = _inspect.signature(fn, eval_str=True)
        else:
            sig = _gateway._eval_str_signature(fn)
    except Exception as e:
        raise TypeError("{}: cannot evaluate the annotations of {}(): {}: {}".format(
            decorator, name, type(e).__name__, e)) from None

    positional, outputs, params = [], [], []
    has_state = False
    for p in sig.parameters.values():
        if p.kind in (_inspect.Parameter.VAR_POSITIONAL, _inspect.Parameter.VAR_KEYWORD):
            raise TypeError("{}: {}(): '{}{}' is not supported, every port and every parameter needs a "
                            "parameter of its own".format(
                                decorator, name, '*' if p.kind is _inspect.Parameter.VAR_POSITIONAL else '**',
                                p.name))
        if state is not None and p.name == 'state':
            if p.kind is not _inspect.Parameter.KEYWORD_ONLY:
                raise TypeError("{0}: {1}(): with state= the function gets the state of the block as the "
                                "keyword-only parameter 'state', but 'state' is a positional parameter here, "
                                "that is an input port. Move it behind a '*', as in def {2}(x, *, state), or "
                                "rename the port".format(decorator, name, fn.__name__))
            if p.default is not _EMPTY:
                raise TypeError("{0}: {1}(): with state= the function gets the state of the block as the "
                                "keyword-only parameter 'state', but 'state={3!r}' has a default value here, "
                                "which makes it a parameter of the block of the same name. Write it without "
                                "a default, as in def {2}(x, *, state), or rename the parameter".format(
                                    decorator, name, fn.__name__, p.default))
            has_state = True
        elif p.kind is _inspect.Parameter.KEYWORD_ONLY:
            (outputs if p.default is _EMPTY else params).append(p)
        elif p.default is not _EMPTY:
            raise TypeError("{0}: {1}(): parameter '{2}' has a default value. A positional parameter is an "
                            "input port; to make '{2}' a parameter of the block, make it keyword-only: "
                            "def {3}(..., *, {2}={4!r})".format(decorator, name, p.name, fn.__name__, p.default))
        else:
            positional.append(p)
    if positional and positional[0].name == 'self':
        raise TypeError("{}: {}() takes self, but a function block is a plain function without it. In a "
                        "class, decorate its work method with gr.ports instead".format(decorator, name))
    if state is not None and not has_state:
        raise TypeError("{0}: {1}(): with state= the function gets the state of the block as the keyword-only "
                        "parameter 'state', which {1}() does not have. Add it, as in def {2}({3}*, state)".format(
                            decorator, name, fn.__name__, ''.join(p.name + ', ' for p in positional)))
    return sig, positional, outputs, params


# What a state must not be: it is handed to the function, which can only
# keep something between calls by changing the object it is given.
_IMMUTABLE = (type(None), bool, int, float, complex, str, bytes, _numpy.generic)


def _state_option(decorator, state, batched=False):
    """The state= argument of a decorator, checked: the function that makes the state, or None."""
    if state is _UNSET:
        return None
    if not callable(state):
        raise TypeError("{0}: state must be a function (or a class) that makes the state of one block, as in "
                        "state=lambda: {{'last': 0.0}} or state=dict, not {1!r}: one value would be shared "
                        "by all the blocks made from the function".format(decorator, state))
    if batched:
        raise TypeError("{}: batched=True cannot be combined with state=. A batched function is called a "
                        "second time with the same items while the block checks it, and must give the same "
                        "result each time, which a function that keeps state does not. Leave batched out; "
                        "without per_item the function gets all items in one call anyway".format(decorator))
    return state


def _state_parameters(decorator, fn, state, params):
    """
    The names of the block parameters that the function that makes the
    state takes: its parameters without a default value, which must be
    parameters of the block.
    """
    try:
        parameters = _inspect.signature(state).parameters.values()
    except (TypeError, ValueError):
        # dict, list and other built-in types: called without arguments
        return ()
    known = [p.name for p in params]
    names = []
    for p in parameters:
        if p.default is not _EMPTY or p.kind in (_inspect.Parameter.VAR_POSITIONAL,
                                                 _inspect.Parameter.VAR_KEYWORD):
            continue
        if p.kind is _inspect.Parameter.POSITIONAL_ONLY or p.name not in known:
            raise TypeError(
                "{0}: {1}(): the function given as state= is called once for every block with the "
                "parameters of the block that it names, but its parameter '{2}' is not a parameter of the "
                "block: {1}() has {3}. A parameter of the block is a keyword-only parameter with a default "
                "value, as in def {4}(..., *, {2}=1, state)".format(
                    decorator, fn.__qualname__, p.name,
                    "the parameter{} {}".format('' if len(known) == 1 else 's', _listed(params))
                    if known else "none", fn.__name__))
        names.append(p.name)
    return tuple(names)


def _state_methods(fn, state, names):
    """
    make_state(blk), which returns a new state for a block from its
    present parameters, and the reset_state method of the block class.
    """
    def make_state(self):
        value = state(**dict((name, getattr(self, name)) for name in names))
        if isinstance(value, _IMMUTABLE):
            raise TypeError(
                "{}(): the function given as state= returned {!r}, which cannot be changed in place, so "
                "nothing would be kept between the calls. Return an object that holds the state: a dict, a "
                "list, a numpy array, an instance of a class".format(fn.__name__, value))
        return value

    def reset_state(self):
        """
        Give the block a new state, made as when the block was made
        but with the present values of its parameters, and return it.
        The function gets it from its next call on.
        """
        self.state = make_state(self)
        return self.state

    reset_state.__qualname__ = fn.__qualname__ + '.reset_state'
    reset_state.__module__ = fn.__module__
    return make_state, reset_state


def _check_parameters(decorator, fn, base, params, state=None):
    """Refuse block parameters whose name the block needs itself."""
    for p in params:
        if p.name in ('name', 'function', 'gateway', 'msg_handlers') or p.name.startswith('_') or \
                (state is not None and p.name in ('state', 'reset_state')) or \
                hasattr(base, p.name) or hasattr(_gateway.block_gateway, p.name):
            raise TypeError("{}: {}(): the parameter '{}' cannot be a parameter of the block, because "
                            "the block has an attribute of that name itself (or the name starts with "
                            "'_'); rename it".format(decorator, fn.__qualname__, p.name))


def _is_tuple_annotation(annotation):
    """True for tuple[A, B], typing.Tuple[A, B] and _output_ports: one output port per entry."""
    return getattr(annotation, '__origin__', None) is tuple and not isinstance(annotation, tuple)


def _annotation_sites(annotation, what):
    """The (what, type) of every type in an annotation whose shape depends on a parameter."""
    if isinstance(annotation, _parameter_vector):
        return [(what, annotation)]
    if _is_tuple_annotation(annotation):
        return [("{}, entry {}".format(what, i), entry)
                for i, entry in enumerate(getattr(annotation, '__args__', ()))
                if isinstance(entry, _parameter_vector)]
    return []


def _resolve_annotation(annotation, values, what):
    """The annotation with every shape that depends on a parameter given its value."""
    if values is None:
        return annotation
    if isinstance(annotation, _parameter_vector):
        return annotation.resolve(values, what)
    if _is_tuple_annotation(annotation) and _annotation_sites(annotation, what):
        return _output_ports([
            entry.resolve(values, "{}, entry {}".format(what, i)) if isinstance(entry, _parameter_vector)
            else entry for i, entry in enumerate(annotation.__args__)])
    return annotation


def _parameter_sites(decorator, fn, in_sig, out_sig, sizes, state=None):
    """
    Find what depends on the parameters of the block: port types such
    as gr.vector(numpy.float32, "n") in the annotations or in in_sig and
    out_sig, and those of sizes, the (name, value) of decim, interp,
    window and hop, that are a name or a function. Return them as a
    list of (what, type or size), and the parameters of the block.
    """
    name = fn.__qualname__
    sig, positional, outputs, params = _split_parameters(decorator, fn, state)
    sites = []
    for which, given, ports in (('in_sig', in_sig, positional), ('out_sig', out_sig, outputs)):
        if given is _UNSET:
            for p in ports:
                sites.extend(_annotation_sites(p.annotation, "{}(): parameter '{}'".format(name, p.name)))
        elif isinstance(given, (list, tuple)):
            sites.extend(("{}(): entry {} of {}".format(name, i, which), entry)
                         for i, entry in enumerate(given) if isinstance(entry, _parameter_vector))
    if out_sig is _UNSET:
        sites.extend(_annotation_sites(sig.return_annotation, "{}(): the return annotation".format(name)))
    for which, size in sizes:
        if _gateway._is_parameter_size(size):
            sites.append(("{}(): {}".format(name, which), size))

    known = [p.name for p in params]
    for what, site in sites:
        try:
            needed = site.parameters if isinstance(site, _parameter_vector) else _gateway._size_parameters(site)
        except TypeError as e:
            raise TypeError("{}: {}: {}".format(decorator, what, e)) from None
        for needed_name in needed:
            if needed_name not in known:
                raise TypeError(
                    "{0}: {1} ({2}) depends on '{3}', which is not a parameter of the block: {4}() has {5}. "
                    "A parameter of the block is a keyword-only parameter with a default value, as in "
                    "def {6}(..., *, {3}=1024)".format(
                        decorator, what,
                        repr(site) if isinstance(site, _parameter_vector) else _gateway._size_text(site),
                        needed_name, name,
                        "the parameter{} {}".format('' if len(known) == 1 else 's', _listed(params))
                        if known else "none", fn.__name__))
    return sites, params


def _signature_types(decorator, fn, which, sig, values=None):
    if isinstance(sig, (str, bytes, type, _numpy.dtype)):
        raise TypeError("{}: {}(): {} must be a list of item types, one per port, not {!r}".format(
            decorator, fn.__qualname__, which, sig))
    types = []
    for i, entry in enumerate(sig or ()):
        if values is not None and isinstance(entry, _parameter_vector):
            entry = entry.resolve(values, "{}(): entry {} of {}".format(fn.__qualname__, i, which))
        try:
            types.append(_numpy.dtype(entry))
        except Exception as e:
            raise TypeError("{}: {}(): entry {} of {} is {!r}, which numpy cannot use as an item type: "
                            "{}".format(decorator, fn.__qualname__, i, which, entry, e)) from None
    return types


def _listed(params):
    return ', '.join("'{}'".format(p.name) for p in params)


def _ports_signature(decorator, fn, in_sig, out_sig, source, values=None, state=None):
    """
    The signature of the work method for fn, for gr.ports to read: self,
    then the port parameters of fn, annotated from in_sig and out_sig
    where those were given. Also returns the block parameters of fn.
    """
    name = fn.__qualname__
    sig, positional, outputs, params = _split_parameters(decorator, fn, state)

    if in_sig is not _UNSET:
        types = _signature_types(decorator, fn, 'in_sig', in_sig, values)
        if not types and len(positional) == 1:
            # A source: its one parameter is the number of items wanted.
            positional = [positional[0].replace(annotation=int)]
        elif len(types) != len(positional):
            raise TypeError("{}: {}(): in_sig has {} entries, but the function has {} positional "
                            "parameter{} ({}); every input port is one positional parameter".format(
                                decorator, name, len(types), len(positional),
                                '' if len(positional) == 1 else 's', _listed(positional) or 'none'))
        else:
            positional = [p.replace(annotation=t) for p, t in zip(positional, types)]
    elif source and len(positional) == 1 and positional[0].annotation is _EMPTY:
        positional = [positional[0].replace(annotation=int)]
    else:
        for p in positional:
            if p.annotation is _EMPTY:
                raise TypeError("{0}: {1}(): parameter '{2}' has no annotation and no in_sig was given, so "
                                "the item type of that input port is missing. Annotate it, as in "
                                "'{2}: numpy.float32', or pass in_sig=[...] to the decorator".format(
                                    decorator, name, p.name))

    ret = sig.return_annotation
    if out_sig is not _UNSET:
        types = _signature_types(decorator, fn, 'out_sig', out_sig, values)
        if outputs:
            if len(types) != len(outputs):
                raise TypeError("{}: {}(): out_sig has {} entries, but the function has {} keyword-only "
                                "parameter{} without default ({}), each of which is one output buffer to "
                                "fill".format(decorator, name, len(types), len(outputs),
                                              '' if len(outputs) == 1 else 's', _listed(outputs)))
            outputs = [p.replace(annotation=t) for p, t in zip(outputs, types)]
            ret = _EMPTY
        elif len(types) == 1:
            ret = types[0]
        else:
            ret = _output_ports(types) if types else _EMPTY
    else:
        for p in outputs:
            if p.annotation is _EMPTY:
                raise TypeError("{0}: {1}(): keyword-only parameter '{2}' has neither a default value nor "
                                "an annotation. Give it a default to make it a parameter of the block "
                                "('{2}=1.0'), or an item type to make it an output buffer that the "
                                "function fills ('{2}: numpy.float32')".format(decorator, name, p.name))

    if values is not None:
        # Shapes that depend on the parameters of the block get their values
        positional, outputs = [
            [p.replace(annotation=_resolve_annotation(p.annotation, values,
                                                      "{}(): parameter '{}'".format(name, p.name)))
             for p in ports] for ports in (positional, outputs)]
        ret = _resolve_annotation(ret, values, "{}(): the return annotation".format(name))

    self_param = _inspect.Parameter('self', _inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return (_inspect.Signature([self_param] + positional + outputs, return_annotation=ret),
            tuple(p.name for p in outputs), params)


# How often a block that calls its function with whole batches compares
# one item of a call with what the function returns for that item alone
_BATCHED_CHECK_EVERY = 64


def _batched_matches(got, want):
    """
    True if the items a function returned for a whole batch are those
    it returned item by item: equal, or for floating point types as
    close as rounding in another order of operations leaves them.
    """
    if got.shape != want.shape:
        return False
    if _numpy.array_equal(got, want):
        return True
    if want.dtype.kind not in 'fc':
        return False
    with _numpy.errstate(all='ignore'):
        same = (got == want) | (_numpy.isnan(got) & _numpy.isnan(want))
        if same.all():
            return True
        finite = _numpy.isfinite(want) & _numpy.isfinite(got)
        if not finite.any():
            return False
        tolerance = _numpy.sqrt(_numpy.finfo(want.dtype).eps)
        scale = _numpy.abs(want[finite]).max()
        close = finite & (_numpy.abs(got - want) <= tolerance * (_numpy.abs(want) + scale))
        return bool((same | close).all())


def _batched_arrays(spec, result, outs):
    """
    What a function returned for a whole batch as one array per output
    port, of the type of the port; a str saying what is wrong with it
    if it is not one array of the right shape per port.
    """
    if spec.out_tuple:
        if not isinstance(result, (tuple, list)) or len(result) != len(outs):
            return "returned {} where a tuple of {} arrays is expected, one per output port".format(
                "a tuple of {}".format(len(result)) if isinstance(result, (tuple, list))
                else type(result).__name__, len(outs))
    else:
        result = (result,)
    arrays = []
    for port, out in enumerate(outs):
        try:
            res = _numpy.asarray(result[port])
        except Exception as error:
            return "returned what numpy cannot read as an array for output port {} ({})".format(port, error)
        if res.shape != out.shape:
            return ("returned an array of shape {} for output port {}, where {} is expected: one entry of "
                    "shape {} for each of the {} items".format(
                        res.shape, port, out.shape, out.shape[1:], out.shape[0]))
        if res.dtype != out.dtype:
            if not _numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
                return "returned {} values for output port {}, which is {}".format(res.dtype, port, out.dtype)
            res = res.astype(out.dtype)
        arrays.append(res)
    return arrays


def _batched_work(loop):
    """
    The work method for batched=True, around the work method that
    calls the function once per item (loop, made by gr.ports with
    per_item=True). It calls the function once with all items, after it
    has seen that this gives the items that the loop gives.

    The state is the attribute _gr_batched of the block: None while
    that has not been seen yet, True from then on, False once the
    function has failed the comparison and the loop is used for good.
    """
    function = loop.__wrapped__
    info = loop.__gr_ports__
    windowed = info.window is not None

    def rows(self, input_items, output_items):
        # One row per call of the loop, as in gr.ports with per_item=True
        interp, decim = self._interp, self._decim
        if windowed:
            ins = _gateway._window_frames(self, input_items)
            if ins is None:
                return None, None
            calls = len(ins[0])
        else:
            calls = len(output_items[0]) // interp
            if decim == 1:
                ins = [x[:calls] for x in input_items]
            else:
                ins = [x[:calls * decim].reshape((calls, decim) + x.shape[1:]) for x in input_items]
        if interp == 1:
            outs = [out[:calls] for out in output_items]
        else:
            outs = [out[:calls * interp].reshape((calls, interp) + out.shape[1:]) for out in output_items]
        return ins, outs

    def give_up(self, reason):
        self.__dict__['_gr_batched'] = False
        _warnings.warn(
            "{}: batched=True, but called with all items at once the function {}. The block calls it once "
            "per item from now on, as with per_item=True, which is slower. For the speed of one call per "
            "batch, write the function so that it also works with more leading axes (axis=-1, "
            "x[..., 0], '...' in einsum, numpy.linalg, @)".format(_gateway._block_desc(self), reason),
            RuntimeWarning, stacklevel=2)

    def differs(arrays, outs):
        for port, (res, out) in enumerate(zip(arrays, outs)):
            if not _batched_matches(res, out):
                return ("returned other values for output port {} than it returns for the items one by "
                        "one".format(port))
        return None

    def check(self, input_items, output_items, produced):
        # The loop has filled the output buffers: the function must
        # return the same for the same items in one call.
        spec = info._spec or info._resolve()
        ins, outs = rows(self, input_items, output_items)
        count = produced // self._interp
        ins = [x[:count] for x in ins]
        outs = [out[:count] for out in outs]
        try:
            arrays = _batched_arrays(spec, function(self, *ins), outs)
        except Exception as error:
            arrays = "raised {}: {}".format(type(error).__name__, error)
        reason = arrays if isinstance(arrays, str) else differs(arrays, outs)
        if reason is not None:
            give_up(self, reason)
        elif count >= 2 and any((x[1:] != x[:1]).any() for x in ins):
            # Seen to agree on items that differ from each other: one
            # item, or equal items, would not tell the axes apart.
            self.__dict__['_gr_batched'] = True
            self.__dict__['_gr_batched_calls'] = 0

    def work(self, input_items, output_items):
        attributes = self.__dict__
        state = attributes.get('_gr_batched')
        if state is not True or '_per_item_done' in attributes:
            produced = loop(self, input_items, output_items)
            if state is None and produced > 0 and '_per_item_done' not in attributes:
                check(self, input_items, output_items, produced)
            return produced

        spec = info._spec or info._resolve()
        ins, outs = rows(self, input_items, output_items)
        if ins is None:
            return 0
        try:
            result = function(self, *ins)
        except Exception as error:
            give_up(self, "raised {}: {}".format(type(error).__name__, error))
            return loop(self, input_items, output_items)
        if isinstance(result, _gateway.gr.work_return_t):
            # gr.WORK_DONE: the loop finds the item that it is returned for
            return loop(self, input_items, output_items)
        arrays = _batched_arrays(spec, result, outs)
        if isinstance(arrays, str):
            give_up(self, arrays)
            return loop(self, input_items, output_items)
        for out, res in zip(outs, arrays):
            out[...] = res

        calls = attributes['_gr_batched_calls'] = attributes['_gr_batched_calls'] + 1
        if calls % _BATCHED_CHECK_EVERY == 0:
            # Now and then, one item on its own
            index = (calls // _BATCHED_CHECK_EVERY) % len(outs[0])
            try:
                single = function(self, *[x[index] for x in ins])
                reason = _batched_arrays(spec, single, [out[index] for out in outs])
            except Exception as error:
                reason = "raised {}: {}".format(type(error).__name__, error)
            if not isinstance(reason, str):
                reason = differs(reason, [out[index] for out in outs])
            if reason is not None:
                give_up(self, reason + " (found later, in a check of one item: output before this call "
                                       "may be affected)")
                return loop(self, input_items, output_items)
        return len(outs[0]) * self._interp

    work.__gr_ports__ = info
    work.__wrapped__ = function
    work.__name__ = 'work'
    work.__doc__ = loop.__doc__
    work.__module__ = loop.__module__
    return work


def _work_method(decorator, fn, in_sig, out_sig, source=False, per_item=False, window=None, values=None,
                 batched=False, state=None):
    """
    The work method of the block class for fn: fn behind a method that
    drops self and adds the block parameters, decorated with gr.ports.
    values: the values of the block parameters, for the shapes that
    depend on them; None if none does. state: the function that makes
    the state of a block, if the function is to get that.
    """
    signature, out_names, params = _ports_signature(decorator, fn, in_sig, out_sig, source, values, state)
    names = tuple(p.name for p in params)

    if state is not None:
        def work(self, *args, **kwargs):
            for name in names:
                kwargs[name] = getattr(self, name)
            kwargs['state'] = self.state
            return fn(*args, **kwargs)
    elif names:
        def work(self, *args, **kwargs):
            for name in names:
                kwargs[name] = getattr(self, name)
            return fn(*args, **kwargs)
    elif out_names:
        def work(self, *args, **kwargs):
            return fn(*args, **kwargs)
    else:
        def work(self, *args):
            return fn(*args)

    # gr.ports reads the ports from this signature. Its messages name
    # the function by __qualname__.
    work.__signature__ = signature
    work.__qualname__ = fn.__qualname__
    work.__module__ = fn.__module__
    work.__doc__ = fn.__doc__
    if type(batched) is not bool:
        raise TypeError("{}: batched must be True or False, not {!r}".format(decorator, batched))
    try:
        method = _gateway.ports(work, per_item=True if batched and per_item is False else per_item, **(window or {}))
    except (TypeError, ValueError) as e:
        message = str(e)
        if message.startswith('gr.ports: '):
            message = decorator + message[len('gr.ports'):]
        if batched and per_item is False:
            message = message.replace('per_item=True', 'batched=True').replace(
                'leave per_item out', 'leave batched out')
        raise type(e)(message) from None
    if batched:
        if not method.__gr_ports__.out_types:
            raise TypeError("{}: {}(): batched=True needs an output port: the block compares what the "
                            "function returns for a batch with what it returns item by item, and a "
                            "function without outputs returns nothing to compare. Leave batched out".format(
                                decorator, fn.__qualname__))
        method = _batched_work(method)
    work.__qualname__ = method.__qualname__ = fn.__qualname__ + '.work'
    return method, params


def _block_class(decorator, fn, base, params, init_block, namespace, check=True, state=None):
    """
    Make the block class for fn; init_block(self, name) calls __init__
    of base. state: the function that makes the state of a block, if
    the blocks have one.
    """
    if check:
        _check_parameters(decorator, fn, base, params, state)
    defaults = dict((p.name, p.default) for p in params)
    namespace = dict(namespace)
    make_state = None
    if state is not None:
        make_state, namespace['reset_state'] = _state_methods(
            fn, state, _state_parameters(decorator, fn, state, params))

    def __init__(self, *args, **kwargs):
        if args:
            raise TypeError("{}() takes its arguments by keyword only ({})".format(
                fn.__name__, ', '.join(list(defaults) + ['name'])))
        name = kwargs.pop('name', None)
        if name is None:
            name = fn.__name__
        elif not isinstance(name, str):
            raise TypeError("{}(): name must be a str, not {!r}".format(fn.__name__, name))
        for key in kwargs:
            if key not in defaults:
                raise TypeError("{}() got an unexpected keyword argument '{}'; it takes {}".format(
                    fn.__name__, key, ', '.join(list(defaults) + ['name'])))
        for key, value in defaults.items():
            setattr(self, key, kwargs.get(key, value))
        if make_state is not None:
            # The state of this block, made from its parameters
            self.state = make_state(self)
        init_block(self, name)

    __init__.__qualname__ = fn.__qualname__ + '.__init__'
    __init__.__module__ = fn.__module__
    namespace.update(
        __init__=__init__,
        __doc__=fn.__doc__,
        __module__=fn.__module__,
        __qualname__=fn.__qualname__,
        function=staticmethod(fn),
        # What help() and inspect.signature() show for the class
        __signature__=_inspect.Signature(
            [p.replace(annotation=_EMPTY) for p in params] +
            [_inspect.Parameter('name', _inspect.Parameter.KEYWORD_ONLY, default=None)]))
    return type(fn.__name__, (base,), namespace)


def _fixed_parameter(fn, name, names, resolve):
    """
    The class attribute for a block parameter that a port shape or a
    rate depends on: it can be set as long as that does not change.
    """
    def get(self):
        try:
            return self.__dict__[name]
        except KeyError:
            raise AttributeError(name) from None

    def set(self, value):
        attributes = self.__dict__
        key = attributes.get('_gr_shape_key')
        if name in attributes and key is not None:
            values = dict((n, getattr(self, n)) for n in names)
            values[name] = value
            if resolve(values) != key:
                raise AttributeError(
                    "{0} '{1}': the parameter '{2}' gives a port its shape or the block its rate, which "
                    "are fixed when the block is made, so it cannot become {3!r}; make a new block: "
                    "{0}({2}={3!r})".format(fn.__name__, self.name(), name, value))
        attributes[name] = value

    return property(get, set, doc="A parameter of the block that the shape of a port or the rate of the "
                                  "block depends on: fixed when the block is made.")


def _function_class(decorator, fn, in_sig, out_sig, sizes, build, state=None):
    """
    Make the block class for fn. build(values) returns (base class,
    init_block, namespace) for _block_class, given the values of the
    block parameters (None if no shape and no rate depends on them).

    If something does depend on them, there is one class for every set
    of shapes and rates: the class returned, for the default values,
    and subclasses of it, made when a block needs them. Calling the
    class returned gives a block of the class that fits the arguments.
    """
    sites, params = _parameter_sites(decorator, fn, in_sig, out_sig, sizes, state)
    if not sites:
        base, init_block, namespace = build(None)
        return _block_class(decorator, fn, base, params, init_block, namespace, state=state)

    defaults = dict((p.name, p.default) for p in params)

    def resolve(values):
        return tuple(site.resolve(values, what) if isinstance(site, _parameter_vector)
                     else _gateway._resolve_size(site, values, what) for what, site in sites)

    try:
        default_key = resolve(defaults)
    except (TypeError, ValueError) as e:
        raise type(e)("{}: {}. That is the default value: a parameter that a shape or a rate depends on "
                      "needs a default that gives a valid one".format(decorator, e)) from None
    base, init_block, namespace = build(defaults)
    namespace = dict(namespace, _gr_shape_class_key=default_key)
    for what, site in sites:
        for name in (site.parameters if isinstance(site, _parameter_vector)
                     else _gateway._size_parameters(site)):
            namespace[name] = _fixed_parameter(fn, name, tuple(defaults), resolve)
    template = _block_class(decorator, fn, base, params, init_block, namespace, state=state)
    classes = {default_key: template}

    def __new__(cls, *args, **kwargs):
        if args or any(key not in defaults and key != 'name' for key in kwargs):
            # __init__ says what is wrong with the arguments
            return object.__new__(cls)
        values = dict(defaults)
        values.update((key, value) for key, value in kwargs.items() if key != 'name')
        key = resolve(values)
        if cls is template:
            cls = classes.get(key)
            if cls is None:
                base, init_block, namespace = build(values)
                cls = classes[key] = _block_class(decorator, fn, template, params, init_block,
                                                  dict(namespace, _gr_shape_class_key=key), check=False,
                                                  state=state)
        elif key != cls._gr_shape_class_key:
            raise TypeError("{0}: this class has the ports and the rate of one set of parameters and "
                            "cannot make a block for others ({1}); call {0}() itself".format(
                                fn.__name__, ', '.join("{}={!r}".format(k, v) for k, v in kwargs.items()
                                                       if k != 'name')))
        blk = object.__new__(cls)
        blk.__dict__['_gr_shape_key'] = key
        return blk

    template.__new__ = staticmethod(__new__)
    return template


def _decorator(make, function, options):
    # Both spellings: @gr.sync_function and @gr.sync_function(...)
    if function is None:
        return lambda fn: make(fn, **options)
    return make(function, **options)


def _rate(decorator, which, value):
    if value is _UNSET:
        raise TypeError("{0} needs {1}=, as in @{0}({1}=4)".format(decorator, which))
    if isinstance(value, bool) or not isinstance(value, (int, _numpy.integer)) or value < 1:
        raise TypeError("{}: {} must be an integer of at least 1, not {!r}".format(decorator, which, value))
    return int(value)


def _window_options(decorator, window, hop, skip_startup):
    """The window arguments of a decorator as keyword arguments for gr.ports; None without window."""
    if window is _UNSET:
        if hop is not _UNSET or skip_startup is not False:
            raise TypeError("{0}: {1} is only understood together with window=, as in "
                            "@{0}(window=64, hop=16)".format(decorator, 'hop' if hop is not _UNSET
                                                             else 'skip_startup'))
        return None
    return dict(window=window, hop=1 if hop is _UNSET else hop, skip_startup=skip_startup)


def _sync_class(decorator, fn, in_sig, out_sig, check=None, per_item=False, window=_UNSET, hop=_UNSET,
                skip_startup=False, batched=False, state=_UNSET):
    _plain_function(decorator, fn, "as in '@{}' above a def".format(decorator))
    options = _window_options(decorator, window, hop, skip_startup)
    state = _state_option(decorator, state, batched)

    def build(values):
        window = options
        if window is not None and values is not None:
            window = dict(window)
            for which in ('window', 'hop'):
                window[which] = _gateway._resolve_size(window[which], values,
                                                       "{}(): {}".format(fn.__qualname__, which))
        work, params = _work_method(decorator, fn, in_sig, out_sig, source=check == 'source',
                                    per_item=per_item, window=window, values=values, batched=batched,
                                    state=state)
        info = work.__gr_ports__
        if check == 'source' and info.in_names:
            raise TypeError("{}: {}() has input ports ({}), which a source cannot have; use "
                            "gr.sync_function".format(decorator, fn.__qualname__, ', '.join(info.in_names)))
        if check == 'source' and not info.out_types:
            raise TypeError("{}: {}() has no output port; add a return annotation or out_sig=[...]".format(
                decorator, fn.__qualname__))
        if check == 'sink' and info.out_types:
            raise TypeError("{}: {}() has output ports ({}), which a sink cannot have; use "
                            "gr.sync_function".format(decorator, fn.__qualname__,
                                                      ', '.join(str(t) for t in info.out_types)))
        if window is not None:
            # One output item per hop input items: a decimator, whose
            # decimation gr.ports takes from the hop.
            return (_gateway.decim_block, lambda self, name: _gateway.decim_block.__init__(self, name),
                    {'work': work})
        return _gateway.sync_block, lambda self, name: _gateway.sync_block.__init__(self, name), {'work': work}

    return _function_class(decorator, fn, in_sig, out_sig,
                           [(which, options[which]) for which in ('window', 'hop')] if options else [], build,
                           state)


def sync_function(function=None, *, in_sig=_UNSET, out_sig=_UNSET, per_item=False, window=_UNSET, hop=_UNSET,
                  skip_startup=False, batched=False, state=_UNSET):
    """
    Make a gr.sync_block class from a function: one output item for
    each input item.

        @gr.sync_function
        def mag_squared(x: np.complex64) -> np.float32:
            return np.abs(x) ** 2

        @gr.sync_function(in_sig=[np.complex64], out_sig=[np.float32])
        def mag2(x):
            return np.abs(x) ** 2

        tb.connect(src, mag_squared(), snk)

    The decorated name is a block class; call it to make a block. The
    positional parameters of the function are the input ports and its
    return annotation gives the output ports, as gr.ports reads them
    from a work method; in_sig and out_sig, if given, are used in place
    of the annotations. Keyword-only parameters with a default value
    are parameters of the block (``scale(gain=2.0)``, ``blk.gain = 3``);
    keyword-only parameters without one are output buffers to fill.
    The block takes ``name=``; the function is ``mag_squared.function``.

    per_item=True calls the function once per item instead of once per
    batch: it gets one item of each input (one vector of a vector port,
    a numpy scalar of a stream port) and returns one item::

        @gr.sync_function(per_item=True)
        def peak_bin(x: (np.float32, 1024)) -> np.int32:
            return np.argmax(x)         # x.shape == (1024,)

    That is simpler to write for vectors and slower, since Python runs
    for every item: several times slower for cheap operations on
    vectors of 1024, and on a stream port, where it is one call per
    sample, about 1 us per sample or 2000 times slower. The function
    must return its items then (no output buffers to fill). See
    gr.ports.

    batched=True is for a function that is written for one item, as
    with per_item=True, and that also works with more leading axes
    (numpy.linalg, ``@``, einsum with ``...``, ``axis=-1``): the block
    calls it once with all items instead of once per item, which is as
    fast as the default form::

        @gr.sync_function(batched=True)
        def solve(a: gr.vector(np.complex64, (4, 4)), b: gr.vector(np.complex64, 4)
                  ) -> gr.vector(np.complex64, 4):
            return np.linalg.solve(a, b[..., None])[..., 0]

    The first calls are made both ways and compared; a function that
    fails the comparison is called once per item from then on, with a
    RuntimeWarning, so the output is that of per_item=True. See the
    module gnuradio.gr.function_blocks for the checks and their cost.

    window=W hands the function sliding windows of the input instead
    of the items: every input is a read-only array of frames, of shape
    (frames, W) + item shape, and the function returns one output item
    per frame. hop=H (default 1) is the distance between the starts of
    two frames, so the block makes one output item for every H input
    items; it is a gr.decim_block then::

        @gr.sync_function(window=64, hop=16)
        def frame_energy(x: np.complex64) -> np.float32:
            return np.sum(np.abs(x) ** 2, axis=-1)      # x.shape == (frames, 64)

    Frame j ends with input item (j + 1) * H - 1: its last H items are
    new and the W - H before them are those of the frames before. The
    stream starts with W - H zeros in their place; skip_startup=True
    drops the frames that hold such zeros. With H > W the items between
    two frames are skipped. With per_item=True the function is called
    once per frame, with arrays of shape (W,) + item shape:

        >>> import numpy
        >>> from gnuradio import gr, gr_unittest
        >>> @gr.sync_function(window=3)
        ... def moving_sum(x: numpy.float32) -> numpy.float32:
        ...     return x.sum(axis=1)
        >>> data = numpy.array([1, 2, 3, 4, 5], dtype=numpy.float32)
        >>> gr_unittest.run_block(moving_sum(), data).tolist()
        [1.0, 3.0, 6.0, 9.0, 12.0]
        >>> @gr.sync_function(window=3, skip_startup=True)
        ... def moving_sum(x: numpy.float32) -> numpy.float32:
        ...     return x.sum(axis=1)
        >>> gr_unittest.run_block(moving_sum(), data).tolist()
        [6.0, 9.0, 12.0]

    See gr.ports for the details: several inputs, the end of the
    stream, tags.

    The length of a gr.vector in the annotations may be the name of a
    parameter of the block, or a function of parameters, and so may
    window and hop; they get their values when the block is made::

        @gr.sync_function
        def spectrum(x: gr.vector(np.complex64, "n"), *, n=1024) -> gr.vector(np.float32, "n"):
            return np.abs(np.fft.fft(x)) ** 2

        blk = spectrum(n=4096)      # ports of complex64 x 4096 and float32 x 4096

    See the module gnuradio.gr.function_blocks for the rules.

    state= gives every block made from the function a state of its
    own, kept between the calls: a function (or a class) that is
    called once per block, with the parameters of the block that it
    names, and whose result the function gets on every call as the
    keyword-only parameter state, to change in place::

        @gr.sync_function(state=lambda: {"last": 0.0})
        def differ(x: np.float32, *, state) -> np.float32:
            y = np.diff(x, prepend=state["last"])
            state["last"] = x[-1]
            return y

    ``blk.state`` is the state of a block and ``blk.reset_state()``
    makes a new one; a flowgraph that is started again goes on with
    the state as it is. Not with batched=True. See the module
    gnuradio.gr.function_blocks for the rules.

    Not available in the function: self, and with it tags and
    messages. See the module gnuradio.gr.function_blocks and gr.ports.
    """
    return _decorator(lambda fn, **options: _sync_class('gr.sync_function', fn, **options),
                      function, dict(in_sig=in_sig, out_sig=out_sig, per_item=per_item, window=window, hop=hop,
                                     skip_startup=skip_startup, batched=batched, state=state))


def source_function(function=None, *, out_sig=_UNSET, state=_UNSET):
    """
    Make a source block class (a gr.sync_block without inputs) from a
    function.

        @gr.source_function
        def ones(n) -> np.float32:
            return np.ones(n, dtype=np.float32)

    The function takes the number of items wanted and returns at most
    that many, or gr.WORK_DONE to end the flowgraph. Its return
    annotation (or out_sig) gives the output ports. The in-place form
    has no n: ``def ones(*, out: np.float32)`` fills out, of the length
    wanted. Returning no items makes the scheduler call again after a
    pause. Otherwise as gr.sync_function, except that there is no
    per_item: a source has no input items to be called for.

    With state= every block has a state of its own that the function
    gets as the keyword-only parameter state, as for gr.sync_function;
    a source that goes on where its last call ended::

        @gr.source_function(state=lambda: {"next": 0})
        def counter(n, *, state) -> np.int32:
            first = state["next"]
            state["next"] += n
            return np.arange(first, first + n, dtype=np.int32)
    """
    return _decorator(lambda fn, **options: _sync_class('gr.source_function', fn, _UNSET, check='source',
                                                        **options),
                      function, dict(out_sig=out_sig, state=state))


def sink_function(function=None, *, in_sig=_UNSET, per_item=False, window=_UNSET, hop=_UNSET,
                  skip_startup=False, state=_UNSET):
    """
    Make a sink block class (a gr.sync_block without outputs) from a
    function.

        @gr.sink_function
        def show(x: np.uint8):
            print(x.tobytes())

    The function returns None, which consumes all the items it was
    given, or gr.WORK_DONE. The arrays it gets are views of the input
    buffers: copy what is kept after the call. With per_item=True the
    function is called once per item, with one item of each input, and
    returns None each time. With window=, hop= and skip_startup= the
    function gets frames of the input, as described for
    gr.sync_function. Otherwise as gr.sync_function, including state=,
    the way for a sink to keep what it has seen (``blk.state``).
    """
    return _decorator(lambda fn, **options: _sync_class('gr.sink_function', fn, out_sig=_UNSET, check='sink',
                                                        **options),
                      function, dict(in_sig=in_sig, per_item=per_item, window=window, hop=hop,
                                     skip_startup=skip_startup, state=state))


def decim_function(function=None, *, decim=_UNSET, in_sig=_UNSET, out_sig=_UNSET, per_item=False,
                   batched=False, state=_UNSET):
    """
    Make a gr.decim_block class from a function: one output item for
    every decim input items.

        @gr.decim_function(decim=4)
        def take_every_fourth(x: np.complex64) -> np.complex64:
            return x[::4]

    The function is given k * decim items and returns at most k.
    With per_item=True it is called once per output item: every input
    is the array of the next decim input items, of shape (decim,) +
    item shape, and it returns one item. With batched=True a function
    written like that is called once with all of them, (calls, decim)
    + item shape, if it gives the same items that way; see
    gr.sync_function. decim may be the name of a
    parameter of the block, or a function of parameters, as the length
    of a gr.vector may: ``@gr.decim_function(decim="factor")`` with
    ``def f(x: np.float32, *, factor=4)``. Otherwise as
    gr.sync_function, including state= (not with batched=True).
    """
    def make(fn, decim, in_sig, out_sig, per_item, batched, state):
        if not _gateway._is_parameter_size(decim):
            decim = _rate('gr.decim_function', 'decim', decim)
        _plain_function('gr.decim_function', fn, "as in '@gr.decim_function(decim=4)' above a def")
        state = _state_option('gr.decim_function', state, batched)

        def build(values):
            rate = _gateway._resolve_size(decim, values or {}, "{}(): decim".format(fn.__qualname__))
            work, params = _work_method('gr.decim_function', fn, in_sig, out_sig, per_item=per_item,
                                        values=values, batched=batched, state=state)
            return (_gateway.decim_block,
                    lambda self, name: _gateway.decim_block.__init__(self, name, decim=rate), {'work': work})

        return _function_class('gr.decim_function', fn, in_sig, out_sig, [('decim', decim)], build, state)

    return _decorator(make, function, dict(decim=decim, in_sig=in_sig, out_sig=out_sig, per_item=per_item,
                                           batched=batched, state=state))


def interp_function(function=None, *, interp=_UNSET, in_sig=_UNSET, out_sig=_UNSET, per_item=False,
                    batched=False, state=_UNSET):
    """
    Make a gr.interp_block class from a function: interp output items
    for each input item.

        @gr.interp_function(interp=2)
        def repeat(x: np.float32) -> np.float32:
            return np.repeat(x, 2)

    The function is given k items and returns at most k * interp, a
    multiple of interp. With per_item=True it is called once per input
    item, gets that item, and returns interp items for each output, as
    an array of shape (interp,) + item shape. With batched=True a
    function written like that is called once with all items and
    returns (calls, interp) + item shape, if it gives the same items
    that way; see gr.sync_function. interp may be the name
    of a parameter of the block, or a function of parameters, as the
    length of a gr.vector may. Otherwise as gr.sync_function,
    including state= (not with batched=True).
    """
    def make(fn, interp, in_sig, out_sig, per_item, batched, state):
        if not _gateway._is_parameter_size(interp):
            interp = _rate('gr.interp_function', 'interp', interp)
        _plain_function('gr.interp_function', fn, "as in '@gr.interp_function(interp=2)' above a def")
        state = _state_option('gr.interp_function', state, batched)

        def build(values):
            rate = _gateway._resolve_size(interp, values or {}, "{}(): interp".format(fn.__qualname__))
            work, params = _work_method('gr.interp_function', fn, in_sig, out_sig, per_item=per_item,
                                        values=values, batched=batched, state=state)
            return (_gateway.interp_block,
                    lambda self, name: _gateway.interp_block.__init__(self, name, interp=rate), {'work': work})

        return _function_class('gr.interp_function', fn, in_sig, out_sig, [('interp', interp)], build, state)

    return _decorator(make, function, dict(interp=interp, in_sig=in_sig, out_sig=out_sig, per_item=per_item,
                                           batched=batched, state=state))


def _message_spec(decorator, fn, name):
    """
    The spec of _msg_types for the annotation of the parameter name of a
    message function ('return': of what it returns). None if there is no
    annotation, or one that says nothing of the message: typing.Any, or
    pmt.pmt_base for the PMT as it is.
    """
    annotation = getattr(fn, '__annotations__', {}).get(name, _msg_types.EMPTY)
    if annotation is _msg_types.EMPTY:
        return None
    try:
        spec = _msg_types._compile_in(annotation, getattr(fn, '__globals__', {}), {})
    except TypeError as error:
        raise TypeError("{}: {}(): {}".format(decorator, fn.__qualname__, error)) from None
    return None if spec.unknown else spec


def message_function(in_port, out_port=None, *, state=_UNSET):
    """
    Make a message block class (a gr.basic_block without stream ports)
    from a function: called for every message that arrives on the
    message port in_port, and what it returns is published on out_port.

        @gr.message_function("in", "out")
        def add_one(msg):
            return pmt.from_long(pmt.to_long(msg) + 1)

        blk = add_one()
        tb.msg_connect(src, "out", blk, "in")

    The function gets the message as a PMT and returns a PMT, or None
    to publish nothing. Without out_port the block has no output port
    and the function must return None. Keyword-only parameters with a
    default value are parameters of the block, and the block takes
    ``name=``, as with gr.sync_function.

    Annotations give the message ports types, as they do for
    gr.msg_handler() and msg_outputs:

        @gr.message_function("in", "out")
        def double(freq: float) -> float:
            return 2 * freq

    The annotation of the parameter is the type of in_port: the message
    is converted to a Python value and checked, and one of another type
    is a gr.MessageTypeError. The annotation of what is returned is the
    type of out_port: the function then returns a Python value, or a
    PMT, of that type, which is checked as publish() does; None still
    publishes nothing, unless the type has None in it. gr.message_ports()
    shows the types and msg_connect() compares them. A side without
    annotation, or annotated with pmt.pmt_base, is as described above.

        >>> from gnuradio import gr, gr_unittest
        >>> @gr.message_function("in", "out")
        ... def double(freq: float) -> float:
        ...     return 2 * freq
        >>> blk = double()
        >>> gr.message_ports(blk).inputs["in"].type, gr.message_ports(blk).outputs["out"].type
        (<class 'float'>, <class 'float'>)
        >>> gr_unittest.run_block(blk, messages={"in": [1.5, 4]}).messages
        {'out': [3, 8]}
        >>> try:
        ...     gr_unittest.run_block(double(), messages={"in": ["fast"]})
        ... except gr.MessageTypeError as error:
        ...     print(error.expected, '/', error.received)
        float / str ('fast')

    state= gives every block a state of its own, which the function
    gets as the keyword-only parameter state, as with
    gr.sync_function::

        @gr.message_function("in", "out", state=lambda: {"count": 0})
        def number(msg, *, state):
            state["count"] += 1
            return pmt.cons(pmt.from_long(state["count"]), msg)
    """
    decorator = 'gr.message_function'
    usage = "as in '@gr.message_function(\"in\", \"out\")' above a def"
    if not isinstance(in_port, str) or not (out_port is None or isinstance(out_port, str)):
        raise TypeError("gr.message_function needs the names of its message ports as str, {}; got "
                        "{!r}".format(usage, in_port if out_port is None else (in_port, out_port)))
    in_pmt = _pmt.intern(in_port)
    out_pmt = None if out_port is None else _pmt.intern(out_port)
    state = _state_option(decorator, state)

    def make(fn):
        _plain_function(decorator, fn, usage)
        sig, positional, outputs, params = _split_parameters(decorator, fn, state)
        if len(positional) != 1 or outputs:
            raise TypeError("{}: {}() must take one positional parameter, the message; any other "
                            "parameter must be keyword-only with a default value (a parameter of the "
                            "block)".format(decorator, fn.__qualname__))
        names = tuple(p.name for p in params)
        # What the annotations say of the messages: None where they say nothing
        in_spec = _message_spec(decorator, fn, positional[0].name)
        out_spec = None if out_pmt is None else _message_spec(decorator, fn, 'return')
        takes_none = False
        if out_spec is not None:
            try:
                out_spec.encode(None)
                takes_none = True
            except TypeError:
                pass

        def handle_message(self, msg):
            if in_spec is not None:
                try:
                    msg = in_spec.from_pmt(msg)
                except _msg_types.MessageTypeError as error:
                    raise error.with_context("{}: message port '{}': ".format(
                        self.gateway.identifier(), in_port)) from error.__cause__
                except ValueError as error:
                    raise ValueError("{}: message port '{}': the message can't be converted to a Python "
                                     "value: {}".format(self.gateway.identifier(), in_port, error)) from error
            arguments = dict((name, getattr(self, name)) for name in names)
            if state is not None:
                arguments['state'] = self.state
            result = fn(msg, **arguments)
            if out_spec is not None:
                if result is not None or takes_none:
                    self.publish(out_port, result)
                return
            if result is None:
                return
            if out_pmt is None:
                raise TypeError("{}: the function must return None, since the block has no output "
                                "message port, not {!r}".format(_gateway._block_desc(self), result))
            if not isinstance(result, _pmt.pmt_base):
                raise TypeError("{}: the function must return a PMT to publish on '{}' (or None to "
                                "publish nothing), not {!r}".format(_gateway._block_desc(self), out_port, result))
            self.message_port_pub(out_pmt, result)

        def init_block(self, name):
            _gateway.basic_block.__init__(self, name, None, None)
            self.message_port_register_in(in_pmt)
            if in_spec is not None:
                _msg_types.set_port_type(self, 'input', in_port, in_spec)
            if out_pmt is not None:
                self.message_port_register_out(out_pmt)
            if out_spec is not None:
                _msg_types.set_port_type(self, 'output', out_port, out_spec)
            self.set_msg_handler(in_pmt, self.handle_message)

        return _block_class(decorator, fn, _gateway.basic_block, params, init_block,
                            {'handle_message': handle_message}, state=state)

    return make
