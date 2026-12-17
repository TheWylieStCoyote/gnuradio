#
# Copyright 2011-2012, 2018, 2020 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Blocks written in Python.

A block is a subclass of one of these classes, which are available as
gr.sync_block, gr.decim_block, gr.interp_block, gr.basic_block,
gr.msg_block and gr.tagged_stream_block:

sync_block: as many output items as input items; also sources and sinks.

decim_block: one output item for every decim input items.

interp_block: interp output items for every input item.

basic_block: no fixed relation between input and output items; also blocks
that only have message ports.

msg_block: a block that only has message ports.

tagged_stream_block: a block that works on one packet of a tagged stream
at a time.

The docstring of each has a complete example. See gateway_block, their
common base class, for what a block can override and call.

Also here, and available in gr under the same names: msg_handler and
pdu_handler, the decorators that make a method the handler of an input
message port; ports, the decorator
that takes the ports of a block from the signature of its work method;
vector, matrix and tensor, names for the item type of a vector port;
record, the item type of a port whose items have named fields;
py_io_signature;
stream_port, stream_ports and stream_port_of, which tell what the ports
of a block carry; and the warning classes BlockDefinitionWarning and
PortTypeWarning. Blocks made from a function are in function_blocks.

Every block has msg_outputs and publish() for its output message ports,
and tags() and add_tag() for the stream tags of the items work() is
called with; its methods for messages and tags take Python values where
they took PMTs, see block_methods.

Message ports can have types: the annotation of a handler is the type of
its port, and a mapping in msg_outputs gives types to output ports, see
msg_handler, publish() and gr.message_ports. The key of a tag can be a
gr.tag_key, which says the type of the value, and a block can declare the
tags it needs and adds with in_tags and out_tags, see gr.tag_keys and
gr.declared_tags.

The examples assume

    >>> import numpy
    >>> from gnuradio import gr
"""

import collections
import collections.abc
import ctypes
import functools
import inspect
import keyword
import math
import operator
from operator import index as _index
import sys
import traceback
import warnings
import weakref

import numpy
import typing as _typing

import pmt

from . import gr_python as gr
from . import tag_utils as _tag_utils
from . import _msg_types
from . import _port_attributes
from . import _tag_types
from .tag_keys import tag_key as _tag_key
from . import declared_tags as _declared_tags
from .gr_python import io_signature  # , io_signaturev
from .gr_python import block_gateway
from . import connect_syntax as _connect_syntax


########################################################################
# Magic to turn pointers into numpy arrays
# http://docs.scipy.org/doc/numpy/reference/arrays.interface.html
########################################################################
def pointer_to_ndarray(addr, dtype, nitems):
    """
    Return a numpy array that uses the memory at an address, without
    copying it. This is how the buffers of the flowgraph are handed to the
    work function of a Python block.

    Args:

    addr (int): address of the first item.

    dtype (numpy.dtype): type of an item; a dtype object, not a type name.

    nitems (int): number of items.

    The array has nitems elements, or the shape (nitems, vlen) for a dtype
    with a shape. It is only valid as long as the memory is.

        >>> buf = numpy.arange(6, dtype=numpy.float32)
        >>> view = gr.gateway.pointer_to_ndarray(buf.ctypes.data, numpy.dtype(numpy.float32), 6)
        >>> view
        array([0., 1., 2., 3., 4., 5.], dtype=float32)
        >>> view[0] = 9
        >>> float(buf[0])
        9.0
        >>> gr.gateway.pointer_to_ndarray(buf.ctypes.data, numpy.dtype((numpy.float32, 3)), 2).shape
        (2, 3)
    """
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
# Explaining common mistakes in the methods of Python blocks
########################################################################


class _block_return_error(TypeError, ValueError, RuntimeError):
    """
    Raised for a return value of work(), general_work() or forecast()
    that the C++ side of the gateway cannot use.

    Without the checks in this file these values fail in different
    places: as a TypeError or ValueError in the gateway code, or as a
    cast error (a RuntimeError in Python terms) once they reach C++.
    This class derives from all of these, so that no failure changes its
    type by being explained.
    """


def _int_castable(value):
    """
    Tell whether the C++ side accepts value where it expects an int.

    This follows what pybind11 does when it converts a Python object to
    a C++ int: float (and its subclasses) is refused, anything with
    __index__ is used as is, other number-like objects go through
    int(), and the result has to fit into 32 bits.
    """
    if isinstance(value, float):
        return False
    try:
        number = operator.index(value)
    except Exception:
        cls = type(value)
        if not (hasattr(cls, '__int__') or hasattr(cls, '__float__')):
            return False
        try:
            number = int(value)
        except Exception:
            return False
    return -2**31 <= number < 2**31


def _short_repr(value):
    """
    A short description of a returned value for an error message
    """
    if value is None:
        return "None"
    text = repr(value)
    if len(text) > 40:
        text = text[:37] + "..."
    return "{} (of type {})".format(text, type(value).__name__)


def _block_kind(block):
    """
    The kind of block this is: the name of the class in this file that
    the block derives from, e.g. "sync_block"
    """
    return next((c.__name__ for c in type(block).__mro__ if c.__module__ == __name__), "gateway_block")


def _describe(block):
    """
    Name a block for an error message: its class, the kind of block it
    is and its block name.
    """
    cls_name = type(block).__name__
    kind = _block_kind(block)
    try:
        kind += " '{}'".format(block.gateway.name())
    except Exception:
        pass
    if kind.startswith(cls_name + " "):
        return kind
    return "{} ({})".format(cls_name, kind)


def _make_io_signature(block, name, arg, sig):
    """
    Make a py_io_signature from a sequence of numpy types. If that
    fails, say for which block, which argument and which entry.
    """
    try:
        return py_io_signature(len(sig), len(sig), sig)
    except TypeError as error:
        where = "{} ('{}'): {}".format(type(block).__name__, name, arg)
        hint = "{} must be a list of numpy types, e.g. [numpy.float32]".format(arg)
        try:
            entries = list(sig)
        except TypeError:
            raise TypeError("{}={!r} is not a list; {}".format(where, sig, hint)) from error
        for index, entry in enumerate(entries):
            try:
                numpy.dtype(entry)
            except TypeError:
                raise TypeError("{}[{}]={!r} is not a numpy type ({}); {}".format(
                    where, index, entry, error, hint)) from error
        raise


def _check_work_result(block, method, result):
    """
    Explain a return value of work() or general_work() that is not a
    number of items. This is only called for values that are not an int.
    Whatever C++ can convert to one, like a numpy integer, passes.
    """
    if _int_castable(result):
        return
    error = _block_return_error
    if method == "work":
        # consume_items() compares the value with 0 before it gets to
        # C++. Keep the type of the error which that causes.
        try:
            bool(result > 0)
        except TypeError:
            error = TypeError
        except Exception:
            pass
    try:
        has_outputs = block.gateway.output_signature().max_streams() != 0
    except Exception:
        has_outputs = True
    raise error(
        '{}: {}() returned {}; it must return the number of output items produced as an int, '
        'e.g. "return len({}_items[0])"'.format(
            _describe(block), method, _short_repr(result), "output" if has_outputs else "input"))


def _check_forecast_result(block, result, ninputs):
    """
    Explain a return value of forecast() that is not a list of the
    number of items required on each input.
    """
    what = None
    if result is None or isinstance(result, (str, bytes)) or not hasattr(type(result), '__iter__'):
        what = _short_repr(result)
    elif isinstance(result, (list, tuple)):
        for index, entry in enumerate(result):
            if not _int_castable(entry):
                what = "{} for input {}".format(_short_repr(entry), index)
                break
    if what is None:
        try:
            if len(result) >= ninputs:
                return
        except TypeError:
            return
        what = "only {} of the {} entries needed".format(len(result), ninputs)
    raise _block_return_error(
        '{}: forecast() returned {}; it must return a list with the number of items required on each '
        'input as an int, e.g. "return [noutput_items] * ninputs"'.format(_describe(block), what))


########################################################################
# io_signature for Python
########################################################################


def _vector_element_type(dtype):
    """
    Validate the element type of a gr.vector and return its canonical
    form: the numpy scalar type where that says everything
    (numpy.complex64), the numpy.dtype itself otherwise (non-native byte
    order, structured types, sized strings).
    """
    if isinstance(dtype, (tuple, list)):
        if isinstance(dtype, tuple) and len(dtype) == 2:
            raise TypeError(
                "gr.vector: the element type must be a scalar type, not the vector type {!r}; for a "
                "multi-dimensional item pass a shape, as in gr.vector(numpy.float32, (4, 8))".format(dtype))
        raise TypeError("gr.vector: {!r} is not a numpy data type".format(dtype))
    if dtype is None:
        raise TypeError("gr.vector: the element type must be a numpy data type, not None")
    try:
        element = numpy.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise TypeError("gr.vector: {!r} is not a numpy data type ({})".format(dtype, error)) from None
    if element.shape:
        raise TypeError(
            "gr.vector: the element type must be a scalar type, not the vector type {!r}; for a "
            "multi-dimensional item pass a shape, as in gr.vector(numpy.float32, (4, 8))".format(dtype))
    if element.hasobject:
        raise TypeError("gr.vector: {!r} holds Python objects, which a stream cannot carry".format(dtype))
    if element.itemsize == 0:
        raise ValueError(
            "gr.vector: {!r} has no fixed item size; give a sized type such as 'S8'".format(dtype))
    if numpy.dtype(element.type) == element:
        return element.type
    return element


def _vector_dimension(length, what="gr.vector: the length"):
    """
    Validate one dimension of a gr.vector and return it as an int. what
    starts the error messages: the type and the argument that is checked.
    """
    if isinstance(length, (bool, numpy.bool_)):
        raise TypeError("{} must be an integer, not {!r}".format(what, length))
    try:
        n = operator.index(length)
    except TypeError:
        raise TypeError("{} must be an integer, not {!r}".format(what, length)) from None
    if n < 1:
        raise ValueError("{} must be at least 1, not {!r}".format(what, length))
    return n


def _is_parameter_size(size):
    """True for a size that is the name of a parameter or a function of parameters."""
    if isinstance(size, str):
        return size.isidentifier() and not keyword.iskeyword(size)
    return callable(size) and not isinstance(size, type)


def _size_parameters(size):
    """The names of the parameters that a size depends on: 'n', or those of lambda n: n // 2 + 1."""
    if isinstance(size, str):
        return (size,)
    try:
        parameters = inspect.signature(size).parameters.values()
    except (TypeError, ValueError) as error:
        raise TypeError("{!r} cannot be used as a size, since its parameters cannot be read ({}); use a "
                        "function, as in lambda n: n // 2 + 1".format(size, error)) from None
    names = []
    for p in parameters:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
                      inspect.Parameter.POSITIONAL_ONLY):
            raise TypeError("{}: a function used as a size gets the parameters of the block by name, so "
                            "'{}' must be a plain named parameter, as in lambda n: n // 2 + 1".format(
                                getattr(size, '__name__', type(size).__name__), p.name))
        if p.default is inspect.Parameter.empty:
            names.append(p.name)
    return tuple(names)


def _size_text(size):
    """How a size reads in a message: 'n', 4, or <lambda>(n)."""
    if isinstance(size, str) or not callable(size):
        return repr(size)
    try:
        names = ', '.join(_size_parameters(size))
    except TypeError:
        names = '...'
    return "{}({})".format(getattr(size, '__name__', type(size).__name__), names)


def _resolve_size(size, values, what):
    """
    The int that a size stands for, given the values of the parameters
    of a block. `what` says what the size is, for the errors.
    """
    if not _is_parameter_size(size):
        return size
    names = _size_parameters(size)
    if isinstance(size, str):
        value = values[size]
        origin = "{}={!r} is".format(size, value)
    else:
        value = size(**dict((name, values[name]) for name in names))
        origin = "{} returned {!r} for {}, which is".format(
            _size_text(size), value, ', '.join("{}={!r}".format(name, values[name]) for name in names))
    if isinstance(value, (bool, numpy.bool_)) or not isinstance(value, (int, numpy.integer)):
        raise TypeError("{}: {} not an integer; it must be an integer of at least 1".format(what, origin))
    if value < 1:
        raise ValueError("{}: {} less than 1; it must be an integer of at least 1".format(what, origin))
    return int(value)


class _parameter_vector(object):
    """
    What gr.vector(dtype, "n") returns: a vector type whose length (or
    one dimension of whose shape) is not a number yet, but the name of
    a parameter of a function block, or a function of such parameters.
    It is not an item type: a function block turns it into a gr.vector
    with resolve() when the block is made.

    gr.matrix(dtype, "m", "n") and gr.tensor(dtype, ("c", "n")) return
    one too, of the kind 'matrix' or 'tensor': it resolves to a
    gr.matrix or a gr.tensor and reads as the call that made it.
    """
    __slots__ = ('element', 'length', 'kind')

    def __init__(self, dtype, length, kind='vector'):
        self.element = _vector_element_type(dtype)
        self.kind = kind
        if kind == 'matrix':
            self.length = tuple(n if _is_parameter_size(n) else _vector_dimension(n, "gr.matrix: " + which)
                                for which, n in zip(('rows', 'cols'), length))
        elif kind == 'tensor':
            self.length = tuple(n if _is_parameter_size(n) else
                                _vector_dimension(n, "gr.tensor: every dimension of the shape") for n in length)
        elif isinstance(length, tuple):
            self.length = tuple(n if _is_parameter_size(n) else _vector_dimension(n) for n in length)
        else:
            self.length = length
        # A function whose parameters cannot be used is refused here
        self.parameters

    @property
    def parameters(self):
        """The names of the parameters that the shape depends on, in order, each once."""
        names = []
        for n in self.length if isinstance(self.length, tuple) else (self.length,):
            if _is_parameter_size(n):
                names.extend(name for name in _size_parameters(n) if name not in names)
        return tuple(names)

    def resolve(self, values, what):
        """The gr.vector for the given values of the parameters."""
        what = "{} ({!r})".format(what, self)
        if self.kind == 'matrix':
            return matrix(self.element, *[_resolve_size(n, values, what) for n in self.length])
        if self.kind == 'tensor':
            return tensor(self.element, tuple(_resolve_size(n, values, what) for n in self.length))
        if isinstance(self.length, tuple):
            return vector(self.element, tuple(_resolve_size(n, values, what) for n in self.length))
        return vector(self.element, _resolve_size(self.length, values, what))

    def __repr__(self):
        if self.kind == 'matrix':
            length = ', '.join(_size_text(n) for n in self.length)
        elif isinstance(self.length, tuple):
            length = '({}{})'.format(', '.join(_size_text(n) for n in self.length),
                                     ',' if len(self.length) == 1 else '')
        else:
            length = _size_text(self.length)
        return "gr.{}({}, {})".format(
            self.kind, self.element.__name__ if isinstance(self.element, type) else repr(self.element), length)


class vector(tuple):
    """
    A vector stream type: every item of the stream is an array of
    ``length`` elements of ``dtype``, as produced by an FFT block. This
    is a stream item type for io signatures, not a PMT vector.

    Args:

    dtype: the numpy type of one element: a numpy scalar type, a
    numpy.dtype or a type name ("complex64").

    length (int): the number of elements in one item, at least 1. A
    tuple of ints, (4, 8), declares multi-dimensional items.

    Use it as an entry of in_sig/out_sig. The work function then gets a
    2-D array of shape (items, length) for that port:

        class spectrum_avg(gr.sync_block):
            def __init__(self, fft_size=1024):
                gr.sync_block.__init__(self, "spectrum_avg",
                                       in_sig=[gr.vector(numpy.complex64, fft_size)],
                                       out_sig=[gr.vector(numpy.float32, fft_size)])

        >>> v = gr.vector(numpy.complex64, 1024)
        >>> v
        gr.vector(complex64, 1024)
        >>> v.dtype, v.vlen, v.itemsize
        (dtype('complex64'), 1024, 8192)
        >>> v == (numpy.complex64, 1024)
        True
        >>> gr.vector("float32", (4, 8)).shape
        (4, 8)

    A gr.vector is the tuple (scalar type, length) that io signatures
    have always accepted, with a name: it compares and hashes equal to
    that tuple, numpy.dtype() reads both alike, and the bare tuple keeps
    working. Type names and dtypes are stored as the numpy scalar type,
    so gr.vector("complex64", 4) == (numpy.complex64, 4); only types that a
    scalar type cannot express (">f4", structured types) stay dtypes.

    A length of 1 is the tuple (dtype, 1), which numpy has so far read
    as the plain scalar type, giving work arrays of shape (items,). Pass
    the shape (1,) to get (items, 1) for certain.

    Items of more than one dimension: gr.matrix(dtype, rows, cols) and
    gr.tensor(dtype, shape) are gr.vector with a shape under a name that
    says what the item is; all three are equal for the same shape. The
    elements of one item are in C order (row-major), as numpy has them
    by default: the last axis varies fastest, so the item of shape
    (rows, cols) is row 0, then row 1, and so on, and element [r, c] is
    number r * cols + c of the item. That is the order in which the
    samples of an item travel through the flowgraph, and so what a C++
    block, a vector of rows * cols, or a file of the stream sees:

        >>> item = numpy.arange(6).reshape(2, 3)    # one item of shape (2, 3)
        >>> item.tolist(), item.ravel().tolist()
        ([[0, 1, 2], [3, 4, 5]], [0, 1, 2, 3, 4, 5])

    The shape is a declaration of the Python block: the stream carries
    the bytes of the item only. connect() compares the shapes of two
    Python blocks (see gr.PortTypeWarning); gr.reshape, gr.flatten and
    gr.transpose in connect() go from one shape to another.

    In the annotations (and in_sig/out_sig) of a function block the
    length, or a dimension of the shape, may instead be the name of a
    keyword-only parameter of the function, or a function of such
    parameters, which get their values when the block is made::

        @gr.sync_function
        def spectrum(x: gr.vector(numpy.complex64, "n"), *, n=1024) -> gr.vector(numpy.float32, "n"):
            return numpy.abs(numpy.fft.fft(x)) ** 2

        blk = spectrum(n=4096)      # ports of complex64 x 4096 and float32 x 4096

    Such a gr.vector(dtype, "n") or gr.vector(dtype, lambda n: n // 2 + 1)
    is not a gr.vector and not an item type yet, only a description
    that gr.sync_function and its relatives understand; an io
    signature and gr.ports in a class refuse it. gr.matrix(dtype, "m",
    "n") and gr.tensor(dtype, ("c", "n")) are such descriptions too,
    of a gr.matrix and of a gr.tensor. See gnuradio.gr.function_blocks.

    Attributes (read-only):

    dtype: numpy.dtype of one element.

    vlen (int): number of elements in one item.

    itemsize (int): size of one item in bytes, dtype.itemsize * vlen.

    shape (tuple): shape of one item; work sees (items,) + shape.
    """

    __slots__ = ()

    def __new__(cls, dtype, length):
        if _is_parameter_size(length) or (isinstance(length, tuple) and
                                          any(_is_parameter_size(n) for n in length)):
            # The name of a parameter of a function block, or a function of them
            return _parameter_vector(dtype, length)
        element = _vector_element_type(dtype)
        if isinstance(length, tuple):
            if not length:
                raise ValueError("gr.vector: the shape must have at least one dimension")
            length = tuple(_vector_dimension(n) for n in length)
        else:
            length = _vector_dimension(length)
        return tuple.__new__(cls, (element, length))

    def __getnewargs__(self):
        """The arguments that make an equal gr.vector, for pickle and copy."""
        return tuple(self)

    def __repr__(self):
        """
        The call that makes this type, with the short name of a numpy
        scalar type.

            >>> gr.vector(numpy.float32, 4)
            gr.vector(float32, 4)
        """
        element = self[0]
        return "gr.vector({}, {!r})".format(
            element.__name__ if isinstance(element, type) else repr(element), self[1])

    @property
    def dtype(self):
        """The numpy.dtype of one element."""
        return numpy.dtype(self[0])

    @property
    def shape(self):
        """The shape of one item, a tuple: (1024,) for a vector of 1024."""
        if self[1] == 1:
            # What (dtype, 1) means is up to numpy, which warns about it.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                return numpy.dtype(self).shape
        return self[1] if isinstance(self[1], tuple) else (self[1],)

    @property
    def vlen(self):
        """The number of elements in one item; the product of the shape."""
        if isinstance(self[1], tuple):
            return int(numpy.prod(self[1], dtype=numpy.int64))
        return self[1]

    @property
    def itemsize(self):
        """The size of one item in bytes."""
        return self.dtype.itemsize * self.vlen


class matrix(vector):
    """
    A matrix stream type: every item of the stream is a matrix of rows x
    cols elements of dtype. A readable spelling of gr.vector(dtype,
    (rows, cols)), for io signatures and annotations:

        class beamform(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "beamform",
                                       in_sig=[gr.matrix(numpy.complex64, 4, 1024)],
                                       out_sig=[gr.vector(numpy.complex64, 1024)])

            def work(self, input_items, output_items):
                # input_items[0] has the shape (items, 4, 1024)
                output_items[0][:] = input_items[0].sum(axis=1)
                return len(output_items[0])

    Args:

    dtype: the numpy type of one element, as for gr.vector.

    rows, cols (int): the shape of one item, each at least 1.

    The work function gets an array of shape (items, rows, cols) for the
    port, so input_items[0][i] is one matrix and input_items[0][i, r, c]
    one element. The elements of an item are in C order (rows one after
    the other, see gr.vector).

        >>> m = gr.matrix(numpy.complex64, 4, 1024)
        >>> m
        gr.matrix(complex64, 4, 1024)
        >>> m.rows, m.cols, m.shape, m.vlen, m.itemsize
        (4, 1024, (4, 1024), 4096, 32768)
        >>> m == gr.vector(numpy.complex64, (4, 1024)) == (numpy.complex64, (4, 1024))
        True
        >>> isinstance(m, gr.vector)
        True

    A gr.matrix is a gr.vector (a subclass), and with it the tuple
    (scalar type, (rows, cols)): it compares and hashes equal to both,
    and is accepted wherever they are. Only its repr and the attributes
    rows and cols are its own. A matrix of one row or of one column is
    not the vector of that length for connect(): (1, 8) and (8, 1) are
    declared shapes of two dimensions.

    In a function block rows and cols may each be the name of a
    parameter of the block, or a function of parameters, as the length
    of a gr.vector may; the block then has a port of gr.matrix with the
    values the block was made with:

        >>> gr.matrix(numpy.complex64, "m", "n")
        gr.matrix(complex64, 'm', 'n')
        >>> @gr.sync_function
        ... def row_sums(x: gr.matrix(numpy.float32, "m", "n"), *, m=2, n=4) -> gr.vector(numpy.float32, "m"):
        ...     return x.sum(axis=-1)
        >>> gr.stream_ports(row_sums(m=3))[0]
        (<gr.stream_port input 0 'x' of row_sums 'row_sums': float32 x (3, 4)>,)
    """

    __slots__ = ()

    def __new__(cls, dtype, rows, cols):
        """
        The matrix type of rows x cols elements of dtype.

            >>> gr.matrix(numpy.float32, 0, 4)
            Traceback (most recent call last):
                ...
            ValueError: gr.matrix: rows must be at least 1, not 0
        """
        if _is_parameter_size(rows) or _is_parameter_size(cols):
            # The name of a parameter of a function block, or a function of them
            return _parameter_vector(dtype, (rows, cols), 'matrix')
        element = _vector_element_type(dtype)
        shape = (_vector_dimension(rows, "gr.matrix: rows"), _vector_dimension(cols, "gr.matrix: cols"))
        return tuple.__new__(cls, (element, shape))

    def __getnewargs__(self):
        """The arguments that make an equal gr.matrix, for pickle and copy."""
        return (self[0],) + self[1]

    def __repr__(self):
        """
        The call that makes this type.

            >>> gr.matrix("float32", 3, 3)
            gr.matrix(float32, 3, 3)
        """
        element = self[0]
        return "gr.matrix({}, {}, {})".format(
            element.__name__ if isinstance(element, type) else repr(element), *self[1])

    @property
    def rows(self):
        """The number of rows of one item: shape[0]."""
        return self[1][0]

    @property
    def cols(self):
        """The number of columns of one item: shape[1]."""
        return self[1][1]


class tensor(vector):
    """
    A tensor stream type: every item of the stream is an array of the
    given shape, of any number of dimensions. A readable spelling of
    gr.vector(dtype, shape), for io signatures and annotations:

        gr.sync_block.__init__(self, "classify",
                               in_sig=[gr.tensor(numpy.float32, (3, 224, 224))],
                               out_sig=[gr.vector(numpy.float32, 1000)])

    Args:

    dtype: the numpy type of one element, as for gr.vector.

    shape: the shape of one item, a tuple or list of ints, each at
    least 1, with at least one dimension.

    The work function gets an array of shape (items,) + shape for the
    port. The elements of an item are in C order (the last axis varies
    fastest, see gr.vector).

        >>> t = gr.tensor(numpy.float32, (3, 224, 224))
        >>> t
        gr.tensor(float32, (3, 224, 224))
        >>> t.shape, t.ndim, t.vlen, t.itemsize
        ((3, 224, 224), 3, 150528, 602112)
        >>> t == gr.vector(numpy.float32, (3, 224, 224)) == (numpy.float32, (3, 224, 224))
        True
        >>> gr.tensor(numpy.float32, (4, 8)) == gr.matrix(numpy.float32, 4, 8)
        True

    A gr.tensor is a gr.vector (a subclass), and with it the tuple
    (scalar type, shape): it compares and hashes equal to both, and is
    accepted wherever they are. Only its repr and ndim are its own. The
    shape is always a tuple, so a tensor of one dimension is
    gr.vector(dtype, (n,)), which as a tuple differs from
    gr.vector(dtype, n) although both declare the same port.

    In a function block a dimension may be the name of a parameter of
    the block, or a function of parameters, as the length of a
    gr.vector may; the block then has a port of gr.tensor with the
    values the block was made with:

        >>> gr.tensor(numpy.float32, ("c", 8, lambda n: 2 * n))
        gr.tensor(float32, ('c', 8, <lambda>(n)))
    """

    __slots__ = ()

    def __new__(cls, dtype, shape):
        """
        The tensor type of the given shape with elements of dtype.

            >>> gr.tensor(numpy.float32, 5)
            Traceback (most recent call last):
                ...
            TypeError: gr.tensor: the shape must be a tuple of ints, as in (3, 224, 224), not 5
        """
        element = _vector_element_type(dtype)
        if not isinstance(shape, (tuple, list)):
            raise TypeError("gr.tensor: the shape must be a tuple of ints, as in (3, 224, 224), not {!r}".format(
                shape))
        if not shape:
            raise ValueError("gr.tensor: the shape must have at least one dimension")
        if any(_is_parameter_size(n) for n in shape):
            # The name of a parameter of a function block, or a function of them
            return _parameter_vector(dtype, tuple(shape), 'tensor')
        shape = tuple(_vector_dimension(n, "gr.tensor: every dimension of the shape") for n in shape)
        return tuple.__new__(cls, (element, shape))

    def __repr__(self):
        """
        The call that makes this type.

            >>> gr.tensor("int16", [2, 3, 4])
            gr.tensor(int16, (2, 3, 4))
        """
        element = self[0]
        return "gr.tensor({}, {!r})".format(
            element.__name__ if isinstance(element, type) else repr(element), self[1])

    @property
    def ndim(self):
        """The number of dimensions of one item: len(shape)."""
        return len(self[1])


def _record_field_type(name, field_type, align):
    """The numpy.dtype of one field of a gr.record, validated."""
    what = "gr.record: field '{}'".format(name)
    if isinstance(field_type, _parameter_vector):
        raise TypeError("{} is {!r}, whose shape depends on a parameter of a function block; the fields of "
                        "a record have fixed shapes".format(what, field_type))
    if field_type is None:
        raise TypeError("{}: the type must be a numpy data type, not None".format(what))
    if isinstance(field_type, vector):
        shape = field_type.shape
        return numpy.dtype((field_type.dtype, shape)) if shape else field_type.dtype
    if isinstance(field_type, list):
        # The fields of a record inside this one
        try:
            return record(field_type, align=align)
        except (TypeError, ValueError) as error:
            raise type(error)("{}: {}".format(what, error)) from None
    if isinstance(field_type, tuple):
        shape = field_type[1] if len(field_type) == 2 else None
        if not (type(shape) is int or (isinstance(shape, tuple) and shape and all(type(n) is int for n in shape))):
            raise TypeError("{} is {!r}; a tuple is an array field (type, length), as gr.vector(type, length) "
                            "is".format(what, field_type))
    try:
        dtype = numpy.dtype(field_type)
    except Exception as error:
        raise TypeError("{}: {!r} is not a numpy data type ({})".format(what, field_type, error)) from None
    if dtype.hasobject:
        raise TypeError("{}: {!r} holds Python objects, which a stream cannot carry".format(what, field_type))
    if dtype.itemsize == 0:
        raise ValueError("{}: {!r} has no fixed item size; give a sized type such as 'S8'".format(
            what, field_type))
    return dtype


def record(*fields, align=False, **named_fields):
    """
    A record stream type: every item of the stream is a record of named
    fields, as a C struct is. Returns the numpy structured dtype of one
    item, for io signatures and annotations:

        iq16 = gr.record(i=numpy.int16, q=numpy.int16)

        class to_complex(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "to_complex", in_sig=[iq16], out_sig=[numpy.complex64])

            def work(self, input_items, output_items):
                x = input_items[0]              # x["i"] and x["q"]: one array per field
                output_items[0][:] = x["i"] + 1j * x["q"]
                return len(x)

    Three forms:

    gr.record(i=numpy.int16, q=numpy.int16): the fields by keyword.

    gr.record([("i", numpy.int16), ("delta f", numpy.float32)]): a list
    of (name, type) pairs, for names that are not Python identifiers
    (or a field called align).

    gr.record(dtype): an existing structured numpy.dtype, checked (it
    must have fields and a fixed size, and hold no Python objects) and
    returned as it is, with its own layout.

    The type of a field is a numpy scalar type (or dtype, or type
    name), gr.vector(type, n), gr.matrix or gr.tensor (or the tuple
    (type, n)) for an array in every record, or another record:

        >>> iq16 = gr.record(i=numpy.int16, q=numpy.int16)
        >>> iq16
        dtype([('i', '<i2'), ('q', '<i2')])
        >>> iq16 == numpy.dtype([("i", numpy.int16), ("q", numpy.int16)])
        True
        >>> iq16.itemsize, iq16.names
        (4, ('i', 'q'))
        >>> burst = gr.record(header=gr.record(seq=numpy.uint32, flags=numpy.uint8),
        ...                   samples=gr.vector(numpy.complex64, 4))
        >>> burst.itemsize, burst["samples"].shape
        (37, (4,))

    What is returned is a plain numpy.dtype, equal to the same dtype
    made with numpy, so everything that takes an item type takes it:
    in_sig and out_sig as a list or a mapping, the annotations of
    gr.ports and of the function blocks, gr.hier_block2 signatures,
    gr.vector(record, n) for a vector of records, gr.stream_ports and
    gr_unittest.run_block. A structured dtype made with numpy alone
    works in all these places too; gr.record is a shorter spelling
    with checks. gr.stream_ports and the messages of connect() show a
    record by its fields:

        >>> class source(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "source", None, [iq16])
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> gr.stream_ports(source())[1][0]
        <gr.stream_port output 0 of source 'source': record(i=int16, q=int16)>

    In work the buffer of a record port is a structured array:
    x["i"] is the array of that field over all items (a view, so
    out["i"][:] = ... writes into the output buffer), x[k] is one
    record. For a port of gr.vector(record, n) the arrays have the
    shape (items, n); for a field that is an array of 4, x["samples"]
    has the shape (items, 4). Fields are not attributes (x.i): that
    would need numpy.recarray, which is much slower.

    A function block with a record input gets the same structured
    array. For a record output it returns a structured array of that
    record (with per_item=True one record: a 0-d structured array or
    an element of one), or fills the output buffer:

        >>> from gnuradio import gr_unittest
        >>> @gr.sync_function
        ... def swap(x: iq16) -> iq16:
        ...     y = numpy.empty(len(x), dtype=iq16)
        ...     y["i"], y["q"] = x["q"], x["i"]
        ...     return y
        >>> data = numpy.array([(1, 2), (3, 4)], dtype=iq16)
        >>> gr_unittest.run_block(swap(), data).tolist()
        [(2, 1), (4, 3)]

    A tuple of one array per field is not accepted there (a tuple
    means one array per output port), nor is a record with other field
    names, which numpy would store field by field in order, whatever
    the names: both are refused with an error that says so.

    Layout. The fields are stored in the order given, which is their
    order in memory. By default the record is packed: every field
    follows the one before it without padding, as in a C struct with
    ``#pragma pack(1)`` or ``__attribute__((packed))``. With align=True
    the fields are padded as a C compiler pads a plain struct on this
    machine, each field at a multiple of its alignment and the whole to
    a multiple of the largest:

        >>> gr.record(flag=numpy.uint8, value=numpy.float64).itemsize
        9
        >>> aligned = gr.record(flag=numpy.uint8, value=numpy.float64, align=True)
        >>> aligned.itemsize, aligned.fields["value"][1]
        (16, 8)

    so that ``struct { uint8_t flag; double value; }`` is the second
    one and sizeof() of it is the item size. A record used as a field
    keeps the layout it was made with: to match nested C structs make
    the inner records with align=True as well. Fields given as a list
    of pairs inside a record are made with the align of that record.

    Byte order is that of the machine (native), as for every stream; a
    field type with an explicit byte order (">i2") is kept as given.

    The names and the types of the fields are a declaration of the
    Python block: the stream carries the bytes of the item only. A C++
    block sees items of itemsize bytes and nothing else, and no check
    is made on a connection to one. Between two Python blocks connect()
    compares the types: two records of the same size that differ in
    the names, the types or the positions of their fields give a
    gr.PortTypeWarning, as a record and a plain type of the same size
    do; the same layout written in another way does not.

        >>> gr.record(i=numpy.int16)
        dtype([('i', '<i2')])
        >>> gr.record(i=numpy.int16, i2=object)
        Traceback (most recent call last):
            ...
        TypeError: gr.record: field 'i2': <class 'object'> holds Python objects, which a stream cannot carry
    """
    if type(align) is not bool:
        raise TypeError("gr.record: align must be True or False, not {!r}. For a field called align use the "
                        "list form: gr.record([('align', type), ...])".format(align))
    if fields and named_fields:
        raise TypeError("gr.record: give the fields either by keyword or as one list of (name, type) pairs, "
                        "not both")
    if len(fields) > 1:
        raise TypeError("gr.record takes the fields by keyword, as in gr.record(i=numpy.int16, q=numpy.int16), "
                        "or as one list of (name, type) pairs; got {} positional arguments".format(len(fields)))
    if fields and isinstance(fields[0], numpy.dtype):
        dtype = fields[0]
        if dtype.names is None or dtype.shape:
            raise TypeError("gr.record: {!r} is not a structured dtype: it has no fields".format(dtype))
        if align and not dtype.isalignedstruct:
            raise TypeError("gr.record: align=True cannot change the layout of an existing dtype; make the "
                            "dtype with align=True, or give the fields")
        if not dtype.names:
            raise ValueError("gr.record: a record needs at least one field")
        if dtype.hasobject:
            raise TypeError("gr.record: {!r} holds Python objects, which a stream cannot carry".format(dtype))
        if dtype.itemsize == 0:
            raise ValueError("gr.record: {!r} has no fixed item size".format(dtype))
        return dtype
    if fields:
        pairs = fields[0]
        if not isinstance(pairs, (list, tuple)) or not all(
                isinstance(pair, tuple) and len(pair) == 2 for pair in pairs):
            raise TypeError("gr.record: the argument must be a list of (name, type) pairs, as in "
                            "gr.record([('i', numpy.int16), ('q', numpy.int16)]), or a structured "
                            "numpy.dtype, not {!r}".format(pairs))
        pairs = list(pairs)
    else:
        pairs = list(named_fields.items())
    if not pairs:
        raise ValueError("gr.record: a record needs at least one field")
    names = []
    for name, _ in pairs:
        if not isinstance(name, str) or not name:
            raise TypeError("gr.record: the name of a field must be a non-empty str, not {!r}".format(name))
        if name in names:
            raise ValueError("gr.record: there are two fields called '{}'".format(name))
        names.append(name)
    return numpy.dtype([(name, _record_field_type(name, field_type, align)) for name, field_type in pairs],
                       align=align)


def _record_layout(dtype):
    """The offsets of the fields of a structured dtype, in the order of its names, and its size."""
    return tuple(dtype.fields[name][1] for name in dtype.names), dtype.itemsize


def _type_name(dtype):
    """How an item type reads in a message: 'complex64', '>i2', 'float32 x 4', 'record(i=int16, q=int16)'."""
    if dtype.shape:
        shape = dtype.shape
        return '{} x {}'.format(_type_name(dtype.base), shape[0] if len(shape) == 1 else shape)
    if dtype.names is not None:
        return _record_text(dtype)
    return dtype.name if dtype.isnative else repr(dtype.str)


def _record_text(dtype):
    """
    A structured dtype as the gr.record call that makes it, with short
    type names: record(i=int16, q=int16). A layout that neither the
    packed nor the aligned form gives is shown with the offset of every
    field and the size.
    """
    names = dtype.names
    if any(len(dtype.fields[name]) > 2 for name in names):
        # Fields with titles: as numpy writes it
        return str(dtype)
    types = [dtype.fields[name][0] for name in names]
    layout = _record_layout(dtype)
    note = None
    try:
        if layout == _record_layout(numpy.dtype(list(zip(names, types)))):
            note = ''
        elif layout == _record_layout(numpy.dtype(list(zip(names, types)), align=True)):
            note = ', align=True'
    except Exception:
        pass
    if note is None:
        fields = ["{!r}: {} at byte {}".format(name, _type_name(field), offset)
                  for name, field, offset in zip(names, types, layout[0])]
        return 'record({}; {} bytes)'.format(', '.join(fields), dtype.itemsize)
    if all(name.isidentifier() and not keyword.iskeyword(name) and name != 'align' for name in names):
        return 'record({}{})'.format(
            ', '.join("{}={}".format(name, _type_name(field)) for name, field in zip(names, types)), note)
    return 'record([{}]{})'.format(
        ', '.join("({!r}, {})".format(name, _type_name(field)) for name, field in zip(names, types)), note)


def _field_names(dtype):
    """The names of the fields of a record and of the records in it, as nested tuples; None for other types."""
    dtype = dtype.base
    if dtype.names is None:
        return None
    return tuple((name, _field_names(dtype.fields[name][0])) for name in dtype.names)


def _record_hint(res, out):
    """
    For the error about what a function returned for an output port:
    what to return instead, if the port carries records and the result
    is not a structured array. res is the array returned, out the
    output buffer.
    """
    if out.dtype.names is None or res.dtype.names is not None:
        return ''
    return (". The port carries records, {}: return a structured array of that type, as in "
            "y = numpy.empty(n, dtype=record); y['{}'] = ...; return y (one array per field, as a tuple or "
            "a list, is not understood)".format(_record_text(out.dtype), out.dtype.names[0]))


def _check_record_fields(blk, port, res, out):
    """
    Refuse records returned for a record port that have other field
    names than the port: numpy stores a record in another field by
    field in order, whatever the names.
    """
    if out.dtype.names is not None and res.dtype.names is not None and res.dtype != out.dtype and \
            _field_names(res.dtype) != _field_names(out.dtype):
        raise TypeError("{}: output port {}: work() returned records with other fields, {}, than those of "
                        "the port, {}; they would be stored field by field in order, whatever the names. "
                        "Return records of the type of the port".format(
                            _block_desc(blk), port, _record_text(res.dtype), _record_text(out.dtype)))


class py_io_signature(object):
    """
    Describes the type/number of ports for block input or output.

    The blocks written in Python take one as in_sig and as out_sig. A
    plain list of numpy types, one per port, is enough for a block with a
    fixed number of ports; a py_io_signature is needed for a block that
    lets the flowgraph decide how many of its ports are connected:

        >>> class add(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = sum(input_items)
        ...         return len(output_items[0])
        >>> sig = gr.py_io_signature(1, -1, [numpy.float32])
        >>> blk = add("add", sig, [numpy.float32])
        >>> blk.input_signature().min_streams(), blk.input_signature().max_streams()
        (1, -1)
        >>> blk.in_sig() is sig
        True
        >>> sig.port_types(3)
        (dtype('float32'), dtype('float32'), dtype('float32'))

    The work function of such a block gets one array for each input that
    is connected.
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

        The types can be anything numpy.dtype() accepts: names, numpy types
        and, for ports with vectors as items, (type, length) tuples. A
        vector port is gr.vector(numpy.complex64, 1024) or the equal tuple.

            >>> sig = gr.py_io_signature(1, 2, ['float32', numpy.complex64])
            >>> list(sig)
            [dtype('float32'), dtype('complex64')]
            >>> sig = gr.py_io_signature(1, 1, [(numpy.float32, 4)])
            >>> sig.gr_io_signature().sizeof_stream_item(0)
            16
        """
        self.__min_ports = min_ports
        self.__max_ports = max_ports
        self.__types = tuple(numpy.dtype(t) for t in type_list)

    def gr_io_signature(self):
        """
        Make/return a gr.io_signature. A non-empty list of sizes is
        required, even if there are no ports.

        The gr.io_signature has the same numbers of ports, and the item
        sizes in bytes of the types; it is what the C++ block is made with.

            >>> sig = gr.py_io_signature(1, 2, [numpy.float32, numpy.complex64])
            >>> io = sig.gr_io_signature()
            >>> io.min_streams(), io.max_streams()
            (1, 2)
            >>> io.sizeof_stream_item(0), io.sizeof_stream_item(1)
            (4, 8)
        """
        return io_signature.makev(self.__min_ports, self.__max_ports,
                                  [t.itemsize for t in self.__types] or [0])

    def port_types(self, nports):
        """
        Return data types for the first nports ports. If nports is
        smaller than the provided type list, return a truncated list. If
        larger, fill with the last type.

        The types are returned as a tuple of numpy.dtype objects, which is
        empty for a signature without types.

            >>> sig = gr.py_io_signature(1, -1, [numpy.float32, numpy.complex64])
            >>> sig.port_types(1)
            (dtype('float32'),)
            >>> sig.port_types(3)
            (dtype('float32'), dtype('complex64'), dtype('complex64'))
            >>> gr.py_io_signature(0, 0, []).port_types(2)
            ()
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

        That is, over port_types(max_ports). For a signature without a
        limit, max_ports -1, call port_types() with a number of ports
        instead.

            >>> list(gr.py_io_signature(1, 3, [numpy.float32, numpy.int16]))
            [dtype('float32'), dtype('int16'), dtype('int16')]
        """
        return iter(self.port_types(self.__max_ports))

    def __hash__(self):
        return hash((self.__min_ports, self.__max_ports, self.__types))


_T = _typing.TypeVar('_T')


def _tag_offset(tag):
    return tag.offset


########################################################################
# Checks of user block classes
########################################################################


class BlockDefinitionWarning(UserWarning):
    """
    A Python block class has a mistake that will make it fail, or be
    ignored, once the flowgraph runs.

    The warning is issued where the mistake is made: at the ``class``
    statement for methods that the gateway cannot call, and at the line
    creating the block for a block without ``work``/``general_work``.

    Like any warning it obeys the standard filters. To silence it:

        warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)

    To turn it into an exception, so that the ``class`` statement or
    the block instantiation raises:

        warnings.simplefilter("error", gr.BlockDefinitionWarning)

    On the command line use ``python -W error::UserWarning``: the
    interpreter handles ``-W`` and ``PYTHONWARNINGS`` before it can
    import gnuradio, and ignores a filter naming this category.
    """


_THIS_FILE = sys._getframe(0).f_code.co_filename

# The calls made by the gateway: parameter names, without self
_WORK_CALL = ('input_items', 'output_items')
_FORECAST_CALL = ('noutput_items', 'ninputs')


def _first_argument(frame):
    code = frame.f_code
    if code.co_argcount < 1:
        return None
    return frame.f_locals.get(code.co_varnames[0])


def _in_class_creation(frame):
    """Is this a frame between __init_subclass__ and the class statement?"""
    name = frame.f_code.co_name
    if name == '__init_subclass__':
        return True
    if name == '__new__':  # a metaclass written in Python
        mcs = _first_argument(frame)
        return isinstance(mcs, type) and issubclass(mcs, type)
    return False


def _warn_block_definition(message, is_internal):
    """
    Issue a BlockDefinitionWarning located at the first frame that is
    neither in this file nor accepted by is_internal(frame).
    """
    stacklevel = 2
    try:
        frame = sys._getframe(1)
        while frame is not None and (
                frame.f_code.co_filename == _THIS_FILE or is_internal(frame)):
            frame = frame.f_back
            stacklevel += 1
        del frame
    except Exception:
        stacklevel = 3
    warnings.warn(message, BlockDefinitionWarning, stacklevel=stacklevel)


def _defined_below_gateway(cls, name):
    """
    Does any class but gateway_block (and object) define the name? What
    gr.tagged_stream_block defines to do its packet handling does not
    count either: its work is a placeholder like that of gateway_block.
    """
    return any(name in vars(klass) for klass in cls.__mro__
               if klass is not gateway_block and klass is not tagged_stream_block and klass is not object)


def _class_kind(cls):
    """
    Return (wrapper class name, method called, method not called), or
    None if the kind of block cannot be told from the base classes.
    """
    mro = cls.__mro__
    sync = [k for k in (sync_block, decim_block, interp_block) if k in mro]
    if tagged_stream_block in mro:
        # A general block to the scheduler, but it is work that gets the packets
        if sync or basic_block in mro:
            return None
        return ('tagged_stream_block', 'work', 'general_work')
    if basic_block in mro:
        if sync:
            return None
        return ('basic_block', 'general_work', 'work')
    if sync:
        return (min(sync, key=mro.index).__name__, 'work', 'general_work')
    return None


def _signature(attr, cls):
    """
    Return (signature, leading arguments) of attr, an entry of the
    __dict__ of cls, when it is called as a method; or None if that
    cannot be told.
    """
    if isinstance(attr, staticmethod):
        func, leading = attr.__func__, ()
    elif isinstance(attr, classmethod):
        func, leading = attr.__func__, (cls,)
    else:
        func, leading = attr, (None,)
    if not inspect.isfunction(func):
        return None
    try:
        # Not following __wrapped__: what gets called is the wrapper.
        return inspect.signature(func, follow_wrapped=False), leading
    except (TypeError, ValueError):
        return None


def _wrong_work_method(cls):
    """
    Return (kind, called, not called) if this very class defines the
    work method that its kind of block never calls, while nothing in
    the class or its bases defines the one that is called.
    """
    kind = _class_kind(cls)
    if kind is None or _defined_below_gateway(cls, 'handle_general_work'):
        return None
    if kind[2] in vars(cls) and not _defined_below_gateway(cls, kind[1]):
        return kind
    return None


def _definition_mistakes(cls):
    """Messages for the mistakes in what the class itself defines"""
    if cls.__module__ == __name__:
        return []
    messages = []
    calls = {}
    if not _defined_below_gateway(cls, 'handle_general_work'):
        kind = _class_kind(cls)
        if kind is not None:
            calls[kind[1]] = _WORK_CALL
        wrong = _wrong_work_method(cls)
        if wrong is not None:
            messages.append(
                "{0} defines {3}() but no {2}(): a gr.{1} only calls "
                "{2}(self, input_items, output_items), so {3}() is never "
                "called. Rename it to {2}, or derive from gr.{4}.".format(
                    cls.__name__, wrong[0], wrong[1], wrong[2],
                    'basic_block' if wrong[1] == 'work' else 'sync_block'))
    if not _defined_below_gateway(cls, 'handle_forecast'):
        calls['forecast'] = _FORECAST_CALL
    calls['start'] = ()
    calls['stop'] = ()
    for method, params in calls.items():
        if method not in vars(cls):
            continue
        if getattr(vars(cls)[method], '__gr_ports__', None) is not None:
            # Made by gr.ports: it takes (input_items, output_items), whatever
            # signature it shows (a function block sets __signature__).
            continue
        found = _signature(vars(cls)[method], cls)
        if found is None:
            continue
        signature, leading = found
        try:
            signature.bind(*(leading + (None,) * len(params)))
        except TypeError as error:
            messages.append(
                "{0}.{1}{2} cannot be called the way GNU Radio calls it, "
                "{1}({3}): {4}. Define it as 'def {1}({5}):'.".format(
                    cls.__name__, method, signature, ', '.join(params),
                    error, ', '.join(('self',) + params)))
    return messages


def _instantiation_mistake(block, block_type, in_sig, out_sig):
    """Message for a block that has no work function to run, or None"""
    cls = type(block)
    method = 'general_work' if block_type == gr.GW_BLOCK_GENERAL else 'work'
    if tagged_stream_block in cls.__mro__:
        method = 'work'
    if method in vars(block):
        return None
    if getattr(cls, method, None) not in (getattr(gateway_block, method), getattr(tagged_stream_block, method)):
        return None
    if _defined_below_gateway(cls, 'handle_general_work'):
        return None
    # Reported already, where that class was defined
    if any(_wrong_work_method(klass) for klass in cls.__mro__
           if issubclass(klass, gateway_block)):
        return None
    # Only a block that must be connected to streams is certain to have
    # its work function called: the scheduler does not call it for a
    # block without connected stream ports (a message-only block).
    if (in_sig.gr_io_signature().min_streams() < 1 and
            out_sig.gr_io_signature().min_streams() < 1):
        return None
    base = 'basic_block' if method == 'general_work' else 'sync_block'
    for klass in cls.__mro__:
        if klass.__module__ == __name__ and klass is not gateway_block:
            base = klass.__name__
            break
    return ("{0} defines neither {1}(self, input_items, output_items) "
            "itself nor inherits it from a base class, but it is a gr.{2} "
            "with stream ports; the flowgraph will fail when it runs.".format(
                cls.__name__, method, base))


########################################################################
# Named stream ports
########################################################################


def _check_port_names(names, what):
    """
    Return names as a tuple, after checking that every one is a valid
    Python identifier and that none is repeated. Raises ValueError.
    """
    names = tuple(names)
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError("{}: port name {!r} is not a valid Python identifier".format(what, name))
        if names.count(name) > 1:
            raise ValueError("{}: port name '{}' is used more than once".format(what, name))
    return names


_list_getitem = list.__getitem__


class _named_items(list):
    """
    The list of port buffers that work() receives from a block whose
    signature is a mapping. It is a list in every respect; in addition a
    buffer is found under the name of its port, as an attribute
    (``x.iq``) and as ``x["iq"]``. Each such block has its own subclass,
    made by _named_items_class.
    """
    __slots__ = ()
    _gr_names = {}
    _gr_kind = 'input'

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                key = self._gr_names[key]
            except KeyError:
                raise KeyError("no {} port named '{}'; the {} ports are: {}".format(
                    self._gr_kind, key, self._gr_kind, ', '.join(self._gr_names))) from None
        return _list_getitem(self, key)

    def __getattr__(self, name):
        raise AttributeError("'{}' object has no attribute '{}'; the {} ports are: {}".format(
            type(self).__name__, name, self._gr_kind, ', '.join(self._gr_names)))


def _named_items_class(names, kind, what):
    """Make the subclass of _named_items for the ports called names."""
    def buffer_property(index, name):
        def get(self):
            return _list_getitem(self, index)

        def set(self, value):
            raise AttributeError("'{0}' is the buffer of an {1} port and cannot be replaced; write into "
                                 "it, as in x.{0}[:] = ...".format(name, kind))

        return property(get, set, doc="The buffer of {} port '{}'.".format(kind, name))

    namespace = {'__slots__': (), '_gr_names': {name: i for i, name in enumerate(names)}, '_gr_kind': kind}
    for index, name in enumerate(names):
        if hasattr(_named_items, name):
            raise ValueError("{}: port name '{}' is also an attribute of the list that work() receives; "
                             "choose another name".format(what, name))
        namespace[name] = buffer_property(index, name)
    return type('named_items', (_named_items,), namespace)


def _split_signature(sig, what):
    """
    Give (signature, names) for an in_sig or out_sig as passed by the
    user. A mapping with string keys names its ports: the item types are
    its values, in order. Anything else has no names (names is None) and
    is returned as it is.
    """
    if isinstance(sig, collections.abc.Mapping) and sig and all(isinstance(key, str) for key in sig):
        names = _check_port_names(sig, what)
        for name in names:
            if sig[name] is None:
                raise ValueError("{}: port '{}' needs an item type, not None".format(what, name))
        return [sig[name] for name in names], names
    return sig, None


def _to_py_io_signature(sig):
    """
    The py_io_signature of an in_sig or out_sig that _split_signature
    has been through: itself, or one port per entry of a sequence of
    numpy types. Used for Python blocks and for Python hier blocks.
    """
    if type(sig) is py_io_signature:
        return sig
    return py_io_signature(len(sig), len(sig), sig)


########################################################################
# Stream port objects: what is known about each stream port of a block
########################################################################


class PortTypeWarning(UserWarning):
    """
    Issued by connect() when an output and an input of two Python blocks
    have items of the same size in bytes but of a different type, as in
    4 x complex64 into 8 x float32, or float32 into int32. The connection
    is made, as it always was; the items are read as the other type. If
    that is intended, silence it with
    ``warnings.filterwarnings('ignore', category=gr.PortTypeWarning)``.

    Also issued when both ports have the same element type and both
    declare a shape of more than one dimension, and the two shapes
    differ: an item of shape (4, 8) into a port that expects (8, 4), or
    (2, 16). The connection is made and the samples arrive in the same
    order (C order, see gr.vector), under the other shape. If that is
    intended, write gr.reshape(shape) between the two in connect(), which
    says so for that connection; gr.transpose changes the order of the
    axes.

    Records (gr.record, numpy structured dtypes) are compared as types
    are: two records of the same size whose fields differ in name, type
    or position give the warning, and so do a record and a plain type
    of the same size; the same fields at the same positions do not,
    however the two were written.

    No warning for the same element type in another arrangement if one
    of the two ports is a plain vector (an item of shape (4, 8) into a
    vector of 32, or the other way round): a vector does not say how its
    samples are arranged. No warning between int8 and uint8, the two
    spellings of a byte. Connections that involve a C++ block, or a
    hier block whose signature is a gr.io_signature, are not checked:
    only the item size is known there. A Python hier block declared with
    numpy types counts as a Python block, seen from outside and, for its
    own ports, from inside.

    Also issued inside a hier block declared with numpy types, when one
    of its own ports is connected to a port of an inner block with items
    of another size, as in ``self.connect(self, inner)`` with a float32
    input and an inner block that takes complex64. That connection is
    accepted when it is made and rejected only when the flowgraph is
    started, with an error that names neither the hier block nor its
    port.
    """


def _block_text(block):
    try:
        return "{} '{}'".format(type(block).__name__, block.name())
    except Exception:
        return type(block).__name__


class stream_port(object):
    """
    One stream port of a block: what is known about the items it carries.
    Read-only; obtained from gr.stream_ports(block), gr.stream_port_of(
    endpoint, direction), or the inputs / outputs attributes of a Python
    block. Message ports are a different thing and are not described.

    Attributes:

    block: the block, as it was given.

    direction: 'input' or 'output'.

    index: the port number, as used by connect().

    name: the name of the port (str), or None if it has none.

    itemsize: the size of one item in bytes. Always known.

    dtype: the numpy.dtype of one sample, e.g. dtype('complex64'). None
    if only the item size is known, which is the case for C++ blocks and
    for hier blocks whose signature is a gr.io_signature.

    shape: the shape of one item: () for a plain stream, (1024,) for a
    vector of 1024, (4, 8) for a two-dimensional item. None if dtype is.

    vlen: the number of samples in one item: 1 for a plain stream, 1024
    for a vector of 1024, 32 for shape (4, 8). None if dtype is None.

    Two ports are equal if they are the same port of the same block.

        >>> class power(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, in_sig={"iq": gr.vector(numpy.complex64, 4)},
        ...                                out_sig={"power": numpy.float32})
        ...     def work(self, input_items, output_items):
        ...         output_items.power[:] = (numpy.abs(input_items.iq) ** 2).sum(axis=1)
        ...         return len(output_items.power)
        >>> blk = power()
        >>> port = blk.inputs[0]
        >>> port
        <gr.stream_port input 0 'iq' of power 'power': complex64 x 4>
        >>> port.name, port.dtype, port.shape, port.vlen, port.itemsize
        ('iq', dtype('complex64'), (4,), 4, 32)
        >>> port == gr.stream_port_of((blk, "iq"), 'input') == gr.stream_ports(blk)[0][0]
        True
    """
    __slots__ = ('_block', '_direction', '_index', '_name', '_itemsize', '_dtype', '_shape')

    def __init__(self, block, direction, index, name, itemsize, dtype=None):
        """
        Made by gr.stream_ports() and gr.stream_port_of(), not by user
        code. dtype is the type of one item, with its shape, or None if
        only itemsize is known.
        """
        if dtype is not None:
            dtype = numpy.dtype(dtype)
            self._shape = tuple(int(n) for n in dtype.shape)
            self._dtype = dtype.base
        else:
            self._shape = None
            self._dtype = None
        self._block = block
        self._direction = direction
        self._index = index
        self._name = name
        self._itemsize = int(itemsize)

    block = property(lambda self: self._block, doc="The block of this port.")
    direction = property(lambda self: self._direction, doc="'input' or 'output'.")
    index = property(lambda self: self._index, doc="The port number.")
    name = property(lambda self: self._name, doc="The name of the port, or None.")
    itemsize = property(lambda self: self._itemsize, doc="The size of one item in bytes.")
    dtype = property(lambda self: self._dtype, doc="The numpy.dtype of one sample, or None if unknown.")
    shape = property(lambda self: self._shape, doc="The shape of one item, () for a stream; None if unknown.")

    @property
    def vlen(self):
        """The number of samples in one item, 1 for a stream; None if unknown."""
        if self._shape is None:
            return None
        vlen = 1
        for n in self._shape:
            vlen *= n
        return vlen

    def _type_text(self, stream_note=False, with_bytes=False):
        # 'complex64', 'complex64 x 1024', 'complex64 x (4, 8)' or, if
        # the type is unknown, '8192 bytes per item'
        if self._dtype is None:
            return '{} bytes per item'.format(self._itemsize)
        text = self._dtype.name if self._dtype.names is None else _record_text(self._dtype)
        if len(self._shape) == 1:
            text += ' x {}'.format(self._shape[0])
        elif self._shape:
            text += ' x {}'.format(self._shape)
        elif stream_note:
            text += ' (a stream)'
        if with_bytes:
            text += ' ({} bytes per item)'.format(self._itemsize)
        return text

    def _port_text(self):
        # "output 0 'power' of power 'power'"
        return '{} {}{} of {}'.format(self._direction, self._index,
                                      '' if self._name is None else " '{}'".format(self._name),
                                      _block_text(self._block))

    def __repr__(self):
        """Which port of which block this is, and what its items are."""
        return '<gr.stream_port {}: {}>'.format(self._port_text(), self._type_text())

    def __eq__(self, other):
        """Equal if both are the same port (direction and number) of the same block object."""
        if not isinstance(other, stream_port):
            return NotImplemented
        return (self._block is other._block and self._direction == other._direction and
                self._index == other._index)

    def __ne__(self, other):
        """The opposite of ==."""
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        """Equal ports hash alike, so ports can be set members and dict keys."""
        return hash((id(self._block), self._direction, self._index))


class _stream_port_tuple(tuple):
    """
    The stream ports of one side of a block: a tuple of gr.stream_port
    with two more attributes, min_streams and max_streams, the least and
    the greatest number of ports that may be connected, as in the
    io_signature of the block (max_streams is -1 for no limit). It also
    finds a port by its name: ports['iq'].
    """

    def __new__(cls, ports, min_streams, max_streams):
        self = tuple.__new__(cls, ports)
        self.min_streams = min_streams
        self.max_streams = max_streams
        return self

    def __getitem__(self, index):
        # as the message ports of gr.message_ports(): also by name
        if isinstance(index, str):
            for port in self:
                if port.name == index:
                    return port
            raise KeyError(index)
        return tuple.__getitem__(self, index)

    def names(self):
        """ The names of the ports; None for a port without name """
        return tuple(port.name for port in self)


class _stream_ports(tuple):
    """ What gr.stream_ports() returns: the pair (inputs, outputs) """
    __slots__ = ()
    inputs = property(lambda self: self[0], doc="The input stream ports: a tuple of gr.stream_port.")
    outputs = property(lambda self: self[1], doc="The output stream ports: a tuple of gr.stream_port.")


def _port_signature(block, direction):
    try:
        signature = block.input_signature() if direction == 'input' else block.output_signature()
        return signature, signature.min_streams(), signature.max_streams()
    except AttributeError:
        raise TypeError("{!r} is not a block: it has no stream signature".format(block)) from None


def _port_names(block, direction):
    names = getattr(block, '_gr_port_names', None)
    if type(names) is not tuple or len(names) != 2:
        return ()
    return names[0 if direction == 'input' else 1] or ()


def _hier_port_types(block, direction):
    # The py_io_signature of one side of a Python hier block that was
    # declared with numpy types; None for anything else.
    types = getattr(block, '_gr_port_types', None)
    if type(types) is not tuple or len(types) != 2:
        return None
    return types[0 if direction == 'input' else 1]


def _make_stream_ports(block, direction, only=None):
    """
    The declared ports of one side of block as a _stream_port_tuple; or,
    with only, just the port of that number (IndexError if the block
    cannot have it).
    """
    signature, min_streams, max_streams = _port_signature(block, direction)
    if only is None:
        indices = range(max_streams if max_streams >= 0 else max(min_streams, 1))
    else:
        if only < 0 or (max_streams >= 0 and only >= max_streams):
            raise IndexError("{} has no {} port {} (number of {} ports: {})".format(
                _block_text(block), direction, only, direction,
                max_streams if min_streams == max_streams else
                '{} or more'.format(min_streams) if max_streams < 0 else
                '{} to {}'.format(min_streams, max_streams)))
        indices = (only,)

    types = ()
    if indices:
        if isinstance(block, gateway_block):
            py_signature = block.in_sig() if direction == 'input' else block.out_sig()
        else:
            py_signature = _hier_port_types(block, direction)
        if py_signature is not None:
            types = py_signature.port_types(indices[-1] + 1)
    names = _port_names(block, direction)
    ports = [stream_port(block, direction, i,
                         names[i] if i < len(names) else None,
                         signature.sizeof_stream_item(i),
                         types[i] if i < len(types) else None)
             for i in indices]
    if only is not None:
        return ports[0]
    return _stream_port_tuple(ports, min_streams, max_streams)


def stream_ports(block):
    """
    The stream ports of any block as a pair (inputs, outputs), which also
    has them as attributes, as gr.message_ports() has the message ports.
    Each is a tuple of gr.stream_port objects, one per declared port, and
    gives a port by its name as well, if it has one:

        inputs, outputs = gr.stream_ports(blk)
        outputs[0].itemsize     # 8192
        outputs[0].dtype        # dtype('complex64'), or None
        outputs[0].vlen         # 1024, or None
        ports = gr.stream_ports(blk)
        ports.inputs["iq"].dtype
        ports.outputs.names()   # ('power',); None for a port without name

    A Python block (gr.sync_block and the like) knows the numpy type of
    its items, so dtype, shape and vlen are set, and so does a Python
    hier block whose ports were declared with numpy types
    (gr.hier_block2("name", in_sig=[numpy.complex64], ...)). For a C++
    block and for a hier block whose signature is a gr.io_signature only
    itemsize is known and dtype, shape and vlen are None. Names are
    those of input_names() / output_names() of Python blocks and Python
    hier blocks; None elsewhere.

    A block that takes a variable number of streams has, in addition to
    the ports listed, inputs.min_streams and inputs.max_streams (and the
    same for outputs): the least and the greatest number of ports that
    may be connected, max_streams being -1 for no limit. Listed are all
    the ports up to max_streams; without a limit, the ports that must be
    connected, and at least one. gr.stream_port_of gives any single
    port, including those past the end of such a list.

    Message ports are not included: see gr.message_ports().

        >>> class power(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, in_sig={"iq": gr.vector(numpy.complex64, 4)},
        ...                                out_sig={"power": numpy.float32})
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> ports = gr.stream_ports(power())
        >>> inputs, outputs = ports
        >>> ports.inputs["iq"]
        <gr.stream_port input 0 'iq' of power 'power': complex64 x 4>
        >>> ports.outputs.names(), outputs[0].dtype, outputs.max_streams
        (('power',), dtype('float32'), 1)
    """
    return _stream_ports((_make_stream_ports(block, 'input'), _make_stream_ports(block, 'output')))


def stream_port_of(endpoint, direction):
    """
    The gr.stream_port of an endpoint as connect() takes it: a block
    (its port 0) or a (block, port) pair, where port is a number or,
    for a block with port names, a name. direction is 'output' for an
    endpoint used as a source and 'input' for one used as a destination:

        port = gr.stream_port_of((fft, 0), 'output')
        port.itemsize, port.dtype, port.vlen

    Works for every block; see gr.stream_ports for what is known of
    each kind. The block is described as seen from outside: inside a
    hier block, a source that is the hier block itself is one of its
    'input' ports.

    Raises IndexError for a port number the block cannot have, ValueError
    for an unknown name or direction, TypeError for anything that is not
    an endpoint.
    """
    if direction not in ('input', 'output'):
        raise ValueError("direction must be 'input' or 'output', not {!r}".format(direction))
    if hasattr(endpoint, 'to_basic_block'):
        block, port = endpoint, 0
    else:
        try:
            block, port = endpoint
        except (TypeError, ValueError):
            raise TypeError("an endpoint is a block or a (block, port) pair, not {!r}".format(endpoint)) from None
    if isinstance(port, str):
        _port_signature(block, direction)
        names = _port_names(block, direction)
        if port not in names:
            raise ValueError("{} has no {} port named '{}'{}".format(
                _block_text(block), direction, port,
                '; its {} ports are: {}'.format(direction, ', '.join(
                    str(i) if name is None else name for i, name in enumerate(names))) if any(names) else ''))
        port = names.index(port)
    elif isinstance(port, bool) or not hasattr(port, '__index__'):
        raise TypeError("a port is a number or a name, not {!r}".format(port))
    return _make_stream_ports(block, direction, int(port))


class _stream_ports_attribute(object):
    # The inputs / outputs attributes of Python blocks. Deliberately not
    # a property: without __set__ an instance attribute of the same name
    # takes precedence, so a block that keeps its own self.inputs or
    # self.outputs works as it did.
    def __init__(self, direction):
        self._direction = direction
        self.__doc__ = (
            "The {0} stream ports of this block: a tuple of gr.stream_port, one per port, each with dtype, "
            "vlen, shape, itemsize, name, index, direction and block; see gr.stream_ports. Message ports are "
            "not included. A block may use the name `{0}s` for an attribute of its own, which then replaces "
            "this one; gr.stream_ports(block) works regardless.".format(direction))

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _make_stream_ports(obj, self._direction)


########################################################################
# gr.ports: the ports of a block, taken from the signature of work()
########################################################################


class _unset_type(object):
    # The default of in_sig/out_sig: "not given". None cannot be used for
    # this, because in_sig=None has always meant "no ports".
    __slots__ = ()

    def __repr__(self):
        return '<not given>'


_UNSET = _unset_type()

_ports_spec = collections.namedtuple(
    '_ports_spec', 'in_names in_types out_types out_tuple size_param out_names in_place general')


class _ports_info(object):
    """
    What gr.ports found in the signature of a work function. Reachable
    as ``type(blk).work.__gr_ports__``. Read-only and provisional: the
    attributes may change when ports become objects of their own.

    in_names (tuple[str]): the names of the input ports (parameter names).

    in_types (tuple[numpy.dtype]): the item types of the input ports.

    out_types (tuple[numpy.dtype]): the item types of the output ports.

    size_param (str or None): the name of the ``int`` parameter of a
    source, which receives the number of items wanted.

    out_names (tuple[str]): the names of the output ports, if they are
    keyword-only parameters; empty if the function returns its items.

    in_place (bool): True if the function fills its output buffers
    (keyword-only parameters, or general_work), False if it returns
    its items.

    per_item (bool): True if the function is called once per item
    (``@gr.ports(per_item=True)``), False if it gets the whole batch.

    window, hop (int or None), skip_startup (bool): the arguments of
    ``@gr.ports(window=64, hop=16)``; window and hop are None without
    a window.
    """
    __slots__ = ('_fn', '_spec', '_per_item', '_window')

    def __init__(self, fn, spec=None, per_item=False, window=None):
        self._fn = fn
        self._spec = spec
        self._per_item = per_item
        # None, or (window, hop, skip_startup)
        self._window = window
        if per_item and spec is not None:
            _check_per_item(fn, spec)
        if window is not None and spec is not None:
            _check_window(fn, spec)

    def _resolve(self):
        # Only does work when an annotation was a string that could not
        # be evaluated when the function was decorated.
        if self._spec is None:
            try:
                spec = _parse_ports(self._fn)
            except NameError as e:
                raise TypeError("gr.ports: cannot evaluate the annotations of {}(): {}".format(
                    self._fn.__qualname__, e)) from None
            if self._per_item:
                _check_per_item(self._fn, spec)
            if self._window is not None:
                _check_window(self._fn, spec)
            self._spec = spec
        return self._spec

    in_names = property(lambda self: self._resolve().in_names)
    in_types = property(lambda self: self._resolve().in_types)
    out_types = property(lambda self: self._resolve().out_types)
    size_param = property(lambda self: self._resolve().size_param)
    out_names = property(lambda self: self._resolve().out_names)
    in_place = property(lambda self: self._resolve().in_place)
    per_item = property(lambda self: self._per_item)
    window = property(lambda self: None if self._window is None else self._window[0])
    hop = property(lambda self: None if self._window is None else self._window[1])
    skip_startup = property(lambda self: self._window is not None and self._window[2])

    def __repr__(self):
        if self._spec is None:
            return '<gr.ports of {}: annotations not evaluated yet>'.format(self._fn.__qualname__)
        if self.out_names:
            outputs = ', '.join('{}: {}'.format(n, t) for n, t in zip(self.out_names, self.out_types))
        else:
            outputs = ', '.join(str(t) for t in self.out_types)
        return '<gr.ports of {}: in ({}) out ({}){}{}>'.format(
            self._fn.__qualname__,
            ', '.join('{}: {}'.format(n, t) for n, t in zip(self.in_names, self.in_types)),
            outputs, ' in place' if self.in_place else ' per item' if self._per_item else '',
            '' if self._window is None else ' window {} hop {}{}'.format(
                self._window[0], self._window[1], ' skip startup' if self._window[2] else ''))


def _eval_str_signature(fn):
    """inspect.signature(fn, eval_str=True) for Python < 3.10."""
    def evaluate(annotation):
        if isinstance(annotation, str):
            return eval(annotation, fn.__globals__)
        return annotation

    sig = inspect.signature(fn)
    return sig.replace(
        parameters=[p.replace(annotation=evaluate(p.annotation)) for p in sig.parameters.values()],
        return_annotation=evaluate(sig.return_annotation))


def _port_dtype(annotation, where):
    """Turn the annotation of one port into a numpy dtype."""
    hint = ''
    if annotation is inspect.Signature.empty:
        raise TypeError("gr.ports: {} needs an annotation giving the item type of the port, "
                        "such as numpy.float32 or (numpy.complex64, 1024)".format(where))
    if annotation is None:
        raise TypeError("gr.ports: {} is annotated None, which is not an item type".format(where))
    if isinstance(annotation, _parameter_vector):
        raise TypeError("gr.ports: {} is annotated {!r}, whose shape depends on a parameter. Only a "
                        "function block (gr.sync_function and its relatives) gives such a shape its "
                        "value, from the arguments the block is made with; a class has its ports "
                        "before __init__ has run, so pass in_sig and out_sig to the __init__ of the "
                        "base class there, as in in_sig=[gr.vector(numpy.complex64, n)]".format(
                            where, annotation))
    if isinstance(annotation, tuple):
        # numpy reads (A, B) with two types as "A viewed as B"; only the
        # vector form (type, length) is a port.
        shape = annotation[1] if len(annotation) == 2 else None
        if not (type(shape) is int or (
                isinstance(shape, tuple) and shape and all(type(n) is int for n in shape))):
            raise TypeError("gr.ports: {} is annotated {!r}; a tuple is a vector port (type, length). "
                            "For several output ports write -> tuple[A, B]".format(where, annotation))
        annotation = tuple(annotation)
    elif getattr(annotation, '__origin__', None) is tuple or annotation is tuple:
        hint = " (tuple[A, B] is only understood as the whole return annotation)"
    try:
        dtype = numpy.dtype(annotation)
    except Exception as e:
        raise TypeError("gr.ports: {} is annotated {!r}, which numpy cannot use as an item type: {}".format(
            where, annotation, e)) from None
    if dtype.itemsize == 0 or dtype.hasobject:
        raise TypeError("gr.ports: {} is annotated {!r}, which is not an item type of fixed size{}".format(
            where, annotation, hint))
    return dtype


def _port_parameters(fn, sig):
    """
    Check the parameter list of fn; return the parameters after self as
    two lists: the positional ones (inputs) and the keyword-only ones
    (outputs that are filled in place).
    """
    name = fn.__qualname__
    params = list(sig.parameters.values())
    if not params or params[0].kind not in (inspect.Parameter.POSITIONAL_ONLY,
                                            inspect.Parameter.POSITIONAL_OR_KEYWORD):
        raise TypeError("gr.ports: {}() must be a method: its first parameter must be self".format(name))
    params = params[1:]
    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError("gr.ports: {}(): '{}{}' is not supported, every input port needs a "
                            "parameter of its own".format(
                                name, '*' if p.kind is inspect.Parameter.VAR_POSITIONAL else '**', p.name))
        if p.default is not inspect.Parameter.empty:
            raise TypeError("gr.ports: {}(): parameter '{}' must not have a default value".format(name, p.name))
    return ([p for p in params if p.kind is not inspect.Parameter.KEYWORD_ONLY],
            [p for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY])


def _parse_ports(fn):
    """
    Read the ports of a block from the signature of its work function.
    Raises TypeError for what is not understood, and NameError if an
    annotation is a string naming something that is not defined (yet).
    """
    name = fn.__qualname__
    try:
        if sys.version_info >= (3, 10):
            sig = inspect.signature(fn, eval_str=True)
        else:
            sig = _eval_str_signature(fn)
    except NameError:
        raise
    except Exception as e:
        raise TypeError("gr.ports: cannot evaluate the annotations of {}(): {}: {}".format(
            name, type(e).__name__, e)) from None

    general = fn.__name__ == 'general_work'
    positional, keyword_only = _port_parameters(fn, sig)
    if keyword_only or general:
        return _parse_in_place_ports(fn, sig, positional, keyword_only, general)

    in_names = []
    in_types = []
    size_param = None
    for p in positional:
        if p.annotation is int:
            if size_param is not None:
                raise TypeError("gr.ports: {}(): only one int parameter is allowed, got '{}' and '{}'".format(
                    name, size_param, p.name))
            size_param = p.name
        else:
            in_names.append(p.name)
            in_types.append(_port_dtype(p.annotation, "{}(): parameter '{}'".format(name, p.name)))
    if size_param is not None and in_names:
        raise TypeError("gr.ports: {}(): int parameter '{}' is only allowed in a source, that is without "
                        "input ports; int means 'the number of items wanted' here. For a port of "
                        "integers use a numpy type such as numpy.int32".format(name, size_param))

    ret = sig.return_annotation
    out_tuple = False
    if ret is inspect.Signature.empty or ret is None:
        out_types = []
    elif getattr(ret, '__origin__', None) is tuple and not isinstance(ret, tuple):
        # tuple[A, B] or typing.Tuple[A, B]: one output port per entry
        args = tuple(getattr(ret, '__args__', ()))
        if not args or args == ((),) or Ellipsis in args:
            raise TypeError("gr.ports: {}(): return annotation {!r} must list one item type per output "
                            "port, as in tuple[A, B]; use -> None for a block without outputs".format(name, ret))
        out_tuple = True
        out_types = [_port_dtype(a, "{}(): entry {} of the return annotation".format(name, i))
                     for i, a in enumerate(args)]
    else:
        out_types = [_port_dtype(ret, "{}(): the return annotation".format(name))]

    if size_param is not None and not out_types:
        raise TypeError("gr.ports: {}(): int parameter '{}' asks for the number of items wanted, but "
                        "there is no output port; add a return annotation".format(name, size_param))
    if not in_names and not out_types:
        raise TypeError("gr.ports: {}() declares neither input nor output ports".format(name))
    return _ports_spec(tuple(in_names), tuple(in_types), tuple(out_types), out_tuple, size_param,
                       (), False, False)


def _parse_in_place_ports(fn, sig, positional, keyword_only, general):
    """
    The ports of a function that fills its output buffers: positional
    parameters are the inputs, keyword-only parameters the outputs.
    """
    name = fn.__qualname__
    for p in positional:
        if p.annotation is int:
            if general:
                why = "general_work finds the number of items wanted as the length of its output buffers"
            else:
                why = ("the keyword-only parameters are the output buffers, and their length is the "
                       "number of items wanted")
            raise TypeError("gr.ports: {}(): int parameter '{}' is not needed here: {}. For a port of "
                            "integers use a numpy type such as numpy.int32".format(name, p.name, why))
    ret = sig.return_annotation
    if not (ret is inspect.Signature.empty or ret is None or ret is int):
        if general and not keyword_only:
            raise TypeError("gr.ports: {}(): general_work cannot return its items (return annotation {!r}), "
                            "since it must also say what it consumed. Make every output port a "
                            "keyword-only parameter, fill it, call self.consume() or "
                            "self.consume_each(), and return the number of items produced".format(name, ret))
        raise TypeError("gr.ports: {}() mixes the two forms: it has keyword-only parameters ({}), which "
                        "are output buffers to fill, and the return annotation {!r}. Either return the "
                        "items (-> item type, no keyword-only parameters), or fill the buffers and "
                        "return the number of items (no return annotation, -> None or -> int)".format(
                            name, ', '.join("'{}'".format(p.name) for p in keyword_only), ret))
    in_types = [_port_dtype(p.annotation, "{}(): parameter '{}'".format(name, p.name)) for p in positional]
    out_types = [_port_dtype(p.annotation, "{}(): keyword-only parameter '{}'".format(name, p.name))
                 for p in keyword_only]
    if not positional and not keyword_only:
        raise TypeError("gr.ports: {}() declares neither input nor output ports".format(name))
    return _ports_spec(tuple(p.name for p in positional), tuple(in_types), tuple(out_types), False, None,
                       tuple(p.name for p in keyword_only), True, general)


def _block_desc(blk):
    try:
        return "{} '{}'".format(type(blk).__name__, blk.name())
    except Exception:
        return type(blk).__name__


def _is_work_done(result):
    if type(result) is int:
        return result == -1
    return isinstance(result, gr.work_return_t) and result == gr.WORK_DONE


def _store_outputs(blk, spec, input_items, output_items, result):
    """Copy what a gr.ports work function returned into the output buffers."""
    nout = len(spec.out_types)
    if type(result) is not numpy.ndarray and _is_work_done(result):
        return -1
    if nout == 0:
        if result is not None:
            raise TypeError("{}: work() has no output ports, so it must return None (all input items "
                            "are consumed) or gr.WORK_DONE, not {!r}".format(_block_desc(blk), result))
        # What the gateway expects from a block that used all its input:
        # the number of output items this call was made for.
        return (len(input_items[0]) - (blk.history() - 1)) * blk._interp // blk._decim
    if result is None:
        raise TypeError("{}: work() returned None; it must return the items of its output port{} "
                        "(or gr.WORK_DONE to finish)".format(_block_desc(blk), 's' if nout > 1 else ''))
    if len(output_items) != nout:
        raise ValueError("{}: work() got {} output buffers for its {} output ports".format(
            _block_desc(blk), len(output_items), nout))
    if spec.out_tuple:
        if not isinstance(result, (tuple, list)) or len(result) != nout:
            raise TypeError("{}: work() must return a tuple of {} arrays, one per output port, not {}".format(
                _block_desc(blk), nout,
                "{} of them".format(len(result)) if isinstance(result, (tuple, list))
                else type(result).__name__))
    else:
        result = (result,)

    produced = None
    for port in range(nout):
        out = output_items[port]
        res = numpy.asarray(result[port])
        if res.ndim == 0:
            raise TypeError("{}: output port {}: work() returned a single value ({!r}); it must return "
                            "an array with one entry per item".format(_block_desc(blk), port, result[port]))
        k = res.shape[0]
        if produced is None:
            produced = k
        elif k != produced:
            raise ValueError("{}: output port {}: work() returned {} items, but {} items for output "
                             "port 0; all output ports must get the same number of items".format(
                                 _block_desc(blk), port, k, produced))
        if k == 0:
            continue
        if k > out.shape[0]:
            interp, decim = blk._interp, blk._decim
            if decim != 1:
                why = " ({} input items offered, decimation {})".format(out.shape[0] * decim, decim)
            elif interp != 1:
                why = " ({} input items to use, interpolation {})".format(out.shape[0] // interp, interp)
            else:
                why = ""
            raise ValueError("{}: output port {}: work() returned {} items, but the output buffer "
                             "takes at most {}{}".format(_block_desc(blk), port, k, out.shape[0], why))
        if res.shape[1:] != out.shape[1:]:
            raise ValueError("{}: output port {}: work() returned items of shape {}, but the port's "
                             "items have shape {} ({}){}".format(
                                 _block_desc(blk), port, res.shape[1:], out.shape[1:], spec.out_types[port],
                                 _record_hint(res, out)))
        if res.dtype != out.dtype and not numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
            raise TypeError("{}: output port {}: work() returned {} items, which cannot be stored in "
                            "a {} port without losing information; convert explicitly{}".format(
                                _block_desc(blk), port, res.dtype, out.dtype, _record_hint(res, out)))
        _check_record_fields(blk, port, res, out)
        numpy.copyto(out[:k], res, casting='same_kind')

    if blk._interp != 1 and produced % blk._interp:
        raise ValueError("{}: work() returned {} items; an interp_block must return a multiple of its "
                         "interpolation {} ({} items for each input item used)".format(
                             _block_desc(blk), produced, blk._interp, blk._interp))
    return produced


_TWO_FORMS = ("either fill the output buffers (keyword-only parameters) and return the number of items, "
              "or return the items (declare the outputs as the return annotation instead, without "
              "keyword-only parameters)")


def _in_place_result(blk, method, general, output_items, result):
    """The number of items produced, from what an in-place gr.ports function returned."""
    space = len(output_items[0]) if output_items else 0
    if result is None:
        return space
    if type(result) is not int:
        if isinstance(result, gr.work_return_t) or isinstance(result, numpy.integer):
            result = int(result)
        elif isinstance(result, (numpy.ndarray, tuple, list)):
            raise TypeError("{}: {}() fills its output buffers in place, so it must return the number of "
                            "items produced (or None for all of them, or gr.WORK_DONE), not {}. A block "
                            "does one or the other: {}".format(
                                _block_desc(blk), method,
                                'an array' if isinstance(result, numpy.ndarray) else 'a ' + type(result).__name__,
                                _TWO_FORMS))
        else:
            raise TypeError("{}: {}() must return the number of items produced as an int (or None for all "
                            "{} of them, or gr.WORK_DONE to finish), not {!r} ({})".format(
                                _block_desc(blk), method, space, result, type(result).__name__))
    if 0 <= result <= space:
        if blk._interp != 1 and result % blk._interp:
            raise ValueError("{}: {}() returned {}; an interp_block must produce a multiple of its "
                             "interpolation {} ({} items for each input item used)".format(
                                 _block_desc(blk), method, result, blk._interp, blk._interp))
        return result
    if result == -1 or (result == -2 and general):
        return result
    if result == -2:
        raise ValueError("{}: {}() returned gr.WORK_CALLED_PRODUCE (-2), which is only understood from "
                         "general_work of a gr.basic_block".format(_block_desc(blk), method))
    if result < 0:
        raise ValueError("{}: {}() returned {}; the number of items produced cannot be negative (to "
                         "finish return gr.WORK_DONE, which is -1)".format(_block_desc(blk), method, result))
    if not output_items:
        raise ValueError("{}: {}() returned {}, but the block has no output ports: return None or 0".format(
            _block_desc(blk), method, result))
    interp, decim = blk._interp, blk._decim
    if decim != 1:
        why = " ({} input items offered, decimation {})".format(space * decim, decim)
    elif interp != 1:
        why = " ({} input items to use, interpolation {})".format(space // interp, interp)
    else:
        why = ""
    raise ValueError("{}: {}() returned {}, but the output buffer{} only {} items{}".format(
        _block_desc(blk), method, result, 's take' if len(output_items) > 1 else ' takes', space, why))


def _in_place_work(fn, info, nin, out_names):
    """The classic (input_items, output_items) method around an in-place gr.ports function."""
    nout = len(out_names)
    method = fn.__name__
    general = method == 'general_work'

    def count_error(self, input_items, output_items):
        return ValueError("{}: {}() got {} input and {} output buffers for its {} input and {} output "
                          "ports".format(_block_desc(self), method, len(input_items), len(output_items),
                                         nin, nout))

    # Each of the common shapes gets a body without loops: this runs
    # once per call of work.
    if nout == 1:
        out_name, = out_names

        @functools.wraps(fn)
        def work(self, input_items, output_items):
            if len(input_items) != nin or len(output_items) != 1:
                raise count_error(self, input_items, output_items)
            out = output_items[0]
            result = fn(self, *input_items, **{out_name: out})
            if result is None:
                return len(out)
            if type(result) is int and 0 <= result <= len(out) and self._interp == 1:
                return result
            return _in_place_result(self, method, general, output_items, result)
    else:
        @functools.wraps(fn)
        def work(self, input_items, output_items):
            if len(input_items) != nin or len(output_items) != nout:
                raise count_error(self, input_items, output_items)
            result = fn(self, *input_items, **dict(zip(out_names, output_items)))
            if result is None:
                return len(output_items[0]) if nout else 0
            return _in_place_result(self, method, general, output_items, result)

    work.__gr_ports__ = info
    return work


_PY_SCALARS = (bool, int, float, complex)
_PER_ITEM_BATCHED = "leave per_item out and write it in the batched form"


def _check_per_item(fn, spec):
    """Refuse what gr.ports(per_item=True) cannot call once per item."""
    name = fn.__qualname__
    if spec.general:
        raise TypeError("gr.ports: {}(): per_item=True is not available for general_work, which must say "
                        "what it consumed on each input; {}".format(name, _PER_ITEM_BATCHED))
    if spec.in_place:
        raise TypeError("gr.ports: {}(): per_item=True needs the returning form, but {}() has keyword-only "
                        "parameters ({}), which are output buffers to fill. Return one item per call "
                        "(declare the outputs as the return annotation instead), or {}".format(
                            name, fn.__name__, ', '.join("'{}'".format(n) for n in spec.out_names),
                            _PER_ITEM_BATCHED))
    if not spec.in_names:
        raise TypeError("gr.ports: {}(): per_item=True needs at least one input port, since every call "
                        "gets one item of each input; for a source {}".format(name, _PER_ITEM_BATCHED))


def _per_item_store(blk, spec, outs, index, result):
    """
    Store what one per-item call returned as item `index` of the output
    buffers, checked; return True if it was gr.WORK_DONE instead.
    """
    if isinstance(result, gr.work_return_t) and result == gr.WORK_DONE:
        return True
    nout = len(outs)
    if nout == 0:
        raise TypeError("{}: work() has no output ports, so it must return None or gr.WORK_DONE, not {!r} "
                        "(item {} of this call)".format(_block_desc(blk), result, index))
    if result is None:
        raise TypeError("{}: work() returned None for item {} of this call; with per_item=True it must "
                        "return one item for its output port{} (or gr.WORK_DONE to finish)".format(
                            _block_desc(blk), index, 's' if nout > 1 else ''))
    if spec.out_tuple:
        if not isinstance(result, (tuple, list)) or len(result) != nout:
            raise TypeError("{}: work() must return a tuple of {} items, one per output port, not {} "
                            "(item {} of this call)".format(
                                _block_desc(blk), nout,
                                "{} of them".format(len(result)) if isinstance(result, (tuple, list))
                                else type(result).__name__, index))
    else:
        result = (result,)
    for port in range(nout):
        out = outs[port]
        res = numpy.asarray(result[port])
        if res.shape != out.shape[1:]:
            if blk._interp != 1:
                want = "each call must return {} items of shape {}, that is an array of shape {}".format(
                    blk._interp, out.shape[2:], out.shape[1:])
            else:
                want = "one item of the port has shape {}".format(out.shape[1:])
            raise ValueError("{}: output port {}: work() returned a value of shape {} for item {} of this "
                             "call, but {} ({}){}".format(
                                 _block_desc(blk), port, res.shape, index, want, spec.out_types[port],
                                 _record_hint(res, out)))
        if res.dtype != out.dtype and not numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
            raise TypeError("{}: output port {}: work() returned a {} value for item {} of this call, "
                            "which cannot be stored in a {} port without losing information; convert "
                            "explicitly{}".format(_block_desc(blk), port, res.dtype, index, out.dtype,
                                                  _record_hint(res, out)))
        _check_record_fields(blk, port, res, out)
        out[index] = res
    return False


def _per_item_work(fn, info):
    """The classic (input_items, output_items) method that calls fn once per item."""
    ndarray = numpy.ndarray
    windowed = info._window is not None

    @functools.wraps(fn)
    def work(self, input_items, output_items):
        spec = info._spec or info._resolve()
        nout = len(spec.out_types)
        if self.__dict__.pop('_per_item_done', False):
            # The call before this one kept its items and ended early.
            return -1
        if len(input_items) != len(spec.in_names):
            raise ValueError("{}: work() got {} input buffers for its {} input ports".format(
                _block_desc(self), len(input_items), len(spec.in_names)))
        if len(output_items) != nout:
            raise ValueError("{}: work() got {} output buffers for its {} output ports".format(
                _block_desc(self), len(output_items), nout))
        interp, decim = self._interp, self._decim
        if windowed:
            # One row per call: a frame of window items
            ins = _window_frames(self, input_items)
            if ins is None:
                return 0
        else:
            if self.history() != 1:
                raise ValueError("{}: gr.ports(per_item=True) does not support a block with history ({}); "
                                 "{}".format(_block_desc(self), self.history(), _PER_ITEM_BATCHED))
            calls = len(output_items[0]) // interp if nout else len(input_items[0]) // decim
            # One row per call: an item, or the decim items of a decimator,
            # or the interp items an interpolator returns.
            if decim == 1:
                ins = [x[:calls] for x in input_items]
            else:
                ins = [x[:calls * decim].reshape((calls, decim) + x.shape[1:]) for x in input_items]
        if interp == 1:
            outs = output_items
        else:
            outs = [out[:calls * interp].reshape((calls, interp) + out.shape[1:]) for out in output_items]

        n = 0
        if nout == 1 and not spec.out_tuple:
            out = outs[0]
            shape = out.shape[1:]
            # What was found to fit is stored without the checks from
            # then on: the types of scalars (a numeric stream port),
            # and the dtypes of arrays of the right shape.
            scalars = numpy.dtype(spec.out_types[0]).kind in 'biufc' and not shape
            fits = {out.dtype.type} if scalars else set()
            dtypes = {out.dtype}
            for args in zip(*ins):
                result = fn(self, *args)
                kind = type(result)
                if kind in fits or (kind is ndarray and result.shape == shape and result.dtype in dtypes):
                    out[n] = result
                elif _per_item_store(self, spec, outs, n, result):
                    break
                elif kind is ndarray:
                    dtypes.add(result.dtype)
                elif scalars and (kind in _PY_SCALARS or isinstance(result, numpy.generic)):
                    fits.add(kind)
                n += 1
            else:
                return n * interp
        else:
            for args in zip(*ins):
                result = fn(self, *args)
                if (nout or result is not None) and _per_item_store(self, spec, outs, n, result):
                    break
                n += 1
            else:
                return n * interp
        # gr.WORK_DONE: the items of the calls before it are kept, and
        # the next call of work ends the block.
        if n == 0:
            return -1
        self.__dict__['_per_item_done'] = True
        return n * interp

    work.__gr_ports__ = info
    return work


_WINDOW_PLAIN = "leave window out and call self.set_history() in __init__"


def _check_window(fn, spec):
    """Refuse what gr.ports(window=...) cannot hand frames to."""
    name = fn.__qualname__
    if spec.general:
        raise TypeError("gr.ports: {}(): window= is not available for general_work, which does its own "
                        "arithmetic of what it needs and consumes; put it on work of a "
                        "gr.decim_block".format(name))
    if spec.in_place:
        raise TypeError("gr.ports: {}(): window= needs the returning form, but {}() has keyword-only "
                        "parameters ({}), which are output buffers to fill. Return one item per frame "
                        "(declare the outputs as the return annotation instead), or {}".format(
                            name, fn.__name__, ', '.join("'{}'".format(n) for n in spec.out_names),
                            _WINDOW_PLAIN))
    if not spec.in_names:
        raise TypeError("gr.ports: {}(): window= needs at least one input port, since it says how the "
                        "input items are handed to {}()".format(name, fn.__name__))


def _window_size(which, value):
    """Validate window or hop of gr.ports and return it as an int."""
    if isinstance(value, (bool, numpy.bool_)) or not isinstance(value, (int, numpy.integer)):
        raise TypeError("gr.ports: {} must be an integer of at least 1, not {!r}".format(which, value))
    if value < 1:
        raise ValueError("gr.ports: {} must be an integer of at least 1, not {!r}".format(which, value))
    return int(value)


def _window_arguments(window, hop, skip_startup):
    """The (window, hop, skip_startup) of gr.ports, checked; None without a window."""
    if window is None:
        if hop is not None or skip_startup is not False:
            raise TypeError("gr.ports: {} is only understood together with window=, as in "
                            "@gr.ports(window=64, hop=16)".format(
                                'hop' if hop is not None else 'skip_startup'))
        return None
    if type(skip_startup) is not bool:
        raise TypeError("gr.ports: skip_startup must be True or False, not {!r}".format(skip_startup))
    return (_window_size('window', window), _window_size('hop', 1 if hop is None else hop), skip_startup)


def _window_decim(blk, name, decim):
    """
    For a gr.decim_block whose work has gr.ports(window=...): the
    decimation, which is the hop. None for any other block.
    """
    info = getattr(getattr(type(blk), 'work', None), '__gr_ports__', None)
    if info is None or info._window is None:
        return None
    hop = info._window[1]
    if decim is not None and decim != hop:
        raise ValueError("{} '{}': decim={!r} differs from hop={} of gr.ports(window=...) on {}(): the "
                         "block makes one output item per hop input items. Leave decim out".format(
                             type(blk).__name__, name, decim, hop, info._fn.__qualname__))
    return hop


def _window_setup(blk):
    """Set the history that the frames of gr.ports(window=...) need, once the C++ block exists."""
    info = type(blk).work.__gr_ports__
    window, hop, skip_startup = info._window
    # The items of a frame that the frame before it has seen already
    overlap = max(window - hop, 0)
    blk.gateway.set_history(overlap + 1)
    if not info.out_types:
        # A sink has no output rate. The scheduler would use the rate to
        # guess how much a sink can take, and with a rate below 1 it
        # waits for ever on the last items of a stream if they are fewer
        # than a hop, instead of asking forecast() and ending the block.
        blk.gateway.set_relative_rate(1, 1)
    # window, hop, the history, and the number of start-up frames still to drop
    blk._gr_window = [window, hop, overlap + 1, -(-overlap // hop) if skip_startup else 0]


def _window_frames(blk, input_items):
    """
    The input buffers of a gr.ports(window=...) block as read-only
    arrays of frames, (frames, window) + item shape. None if this call
    only dropped start-up frames (skip_startup), which it has consumed.
    """
    state = blk._gr_window
    window, hop, history, skip = state
    if blk.gateway.history() != history:
        raise ValueError("{}: gr.ports(window={}, hop={}) has set the history of the block to {}, but it "
                         "is {} now; do not call set_history() in such a block".format(
                             _block_desc(blk), window, hop, history, blk.gateway.history()))
    frames = (len(input_items[0]) - (history - 1)) // hop
    if skip:
        drop = min(skip, frames)
        state[3] = skip - drop
        blk.gateway.consume_each(drop * hop)
        return None
    result = []
    for x in input_items:
        if (frames - 1) * hop + window > len(x):
            raise ValueError("{}: work() got {} input items, which do not hold {} frames of {} items "
                             "every {} items".format(_block_desc(blk), len(x), frames, window, hop))
        step = x.strides[0]
        result.append(numpy.lib.stride_tricks.as_strided(
            x, (frames, window) + x.shape[1:], (step * hop, step) + x.strides[1:], writeable=False))
    return result


def _window_work(fn, info):
    """The classic (input_items, output_items) method that hands frames to fn."""
    @functools.wraps(fn)
    def work(self, input_items, output_items):
        spec = info._spec or info._resolve()
        if len(input_items) != len(spec.in_names):
            raise ValueError("{}: work() got {} input buffers for its {} input ports".format(
                _block_desc(self), len(input_items), len(spec.in_names)))
        frames = _window_frames(self, input_items)
        if frames is None:
            return 0
        return _store_outputs(self, spec, input_items, output_items, fn(self, *frames))

    work.__gr_ports__ = info
    return work


def _ports_work(fn, per_item=False, window=None, hop=None, skip_startup=False):
    if not inspect.isfunction(fn):
        raise TypeError("gr.ports must decorate the work method of a block, not {!r}".format(fn))
    if type(per_item) is not bool:
        raise TypeError("gr.ports: per_item must be True or False, not {!r}".format(per_item))
    window = _window_arguments(window, hop, skip_startup)
    spec = None
    positional, keyword_only = _port_parameters(fn, inspect.signature(fn))
    try:
        spec = _parse_ports(fn)
    except NameError:
        # A string annotation names something that is not defined yet:
        # try again when the first block is made.
        pass
    info = _ports_info(fn, spec, per_item, window)
    if spec is None and (per_item or window is not None) and (keyword_only or fn.__name__ == 'general_work'):
        # Known without the annotations: no need to wait for them.
        (_check_per_item if per_item else _check_window)(
            fn, _ports_spec((), (), (), False, None, tuple(p.name for p in keyword_only),
                            True, fn.__name__ == 'general_work'))
    if per_item:
        return _per_item_work(fn, info)
    if window is not None:
        return _window_work(fn, info)
    if keyword_only or fn.__name__ == 'general_work':
        return _in_place_work(fn, info, len(positional), tuple(p.name for p in keyword_only))

    @functools.wraps(fn)
    def work(self, input_items, output_items):
        spec = info._spec or info._resolve()
        if spec.size_param is not None:
            result = fn(self, len(output_items[0]))
        else:
            if len(input_items) != len(spec.in_names):
                raise ValueError("{}: work() got {} input buffers for its {} input ports".format(
                    _block_desc(self), len(input_items), len(spec.in_names)))
            result = fn(self, *input_items)
        return _store_outputs(self, spec, input_items, output_items, result)

    work.__gr_ports__ = info
    return work


def ports(*args, **kwargs):
    """
    Declare the ports of a Python block on its work method.

    Without the decorator a block states its ports twice: as in_sig and
    out_sig in __init__, and again in work, which indexes input_items
    and output_items. With it, work is a function of its input ports
    that returns its output, and the block's signature is read from the
    annotations::

        class scaled_power(gr.sync_block):
            def __init__(self, gain=1.0):
                gr.sync_block.__init__(self, "scaled_power")
                self.gain = gain

            @gr.ports
            def work(self, iq: np.complex64, ref: np.float32) -> np.float32:
                return self.gain * np.abs(iq) ** 2 * ref

    Inputs: every parameter after self is one input port, in order. Its
    annotation is the item type: anything numpy.dtype() accepts in an
    io signature, including (np.complex64, 1024) for a port of vectors.
    The parameter receives the numpy view of the input buffer that the
    classic work finds in input_items[i], of shape (n,) or (n, 1024).
    The parameter name is the name of the port, which connect accepts
    in place of the port number: tb.connect(src, (blk, "ref")). In a string
    annotation (from __future__ import annotations) write an expression
    such as "np.float32", not a numpy type name such as "float32".

    Outputs: the return annotation. One type is one output port, and
    work returns one array (or anything numpy.asarray() accepts) with
    one entry per item. ``-> tuple[A, B]`` (or typing.Tuple[A, B]) is
    one output port per entry, and work returns a tuple of that many
    arrays, all of the same length. A plain tuple ``-> (np.float32,
    1024)`` is one port of vectors, as in out_sig; among several
    outputs it needs the builtin form, ``-> tuple[(np.float32, 1024),
    np.float32]`` (Python 3.9), since typing.Tuple refuses it.

    Sinks: without return annotation, or with ``-> None``, the block has
    no outputs. work returns None, and all the input items it was given
    count as consumed.

    Sources: a block without input ports may take one parameter
    annotated int, as in ``def work(self, n: int) -> np.float32``. It
    receives the number of items the output buffer can take; int is
    only understood this way in a source. Returning fewer than n items
    is fine. A source returning no items is called again after a pause
    (the block's blkd_input_timer_value(), 250 ms unless changed).

    Finishing: work returns gr.WORK_DONE (or -1) instead of data, which
    means the same as in the classic form: the block is done and
    produces nothing in this call. This holds for every kind of block.

    The result: the number of items returned is the number of items
    produced; it may be less than the output buffer takes, but not
    more, and the item shape must be the port's. The data is copied
    into the output buffer with numpy's 'same_kind' casting: float64
    results are stored in a float32 port, since numpy arithmetic often
    promotes, but complex results in a float port, or float results in
    an integer port, raise TypeError. A single value (scalar) is an
    error. An empty result produces nothing. Returning (a view of) an
    input array is fine.

    Kinds of blocks: in a gr.sync_block the items returned are also the
    input items consumed. In a gr.decim_block, work is given
    k * decim input items and returns at most k items; each item
    returned consumes decim input items. In a gr.interp_block, work is
    given k input items and returns at most k * interp items, a
    multiple of interp; every interp items returned consume one input
    item. A block with history gets history() - 1 more input items than
    that, as in the classic form.

    Filling the outputs in place: instead of returning its items, work
    may take its output buffers as keyword-only parameters and write
    into them, which saves the copy::

        @gr.ports
        def work(self, x: np.complex64, *, out: np.complex64):
            np.multiply(x, 2, out=out)

    Every keyword-only parameter is one output port, in order; the
    annotation is the item type and the name is the name of the port,
    as for the inputs. The parameter receives the numpy view of the output
    buffer that the classic work finds in output_items[i]; assign to
    its items (``out[:] = ...``, ``out[:n] = ...``, ``out=out``), since
    ``out = ...`` only rebinds the name. work then returns the number
    of items produced, as the classic work does: None (or no return
    statement) means all of len(out); an int n means the first n items
    of every output, 0 <= n <= len(out), and a multiple of interp in an
    interp_block; gr.WORK_DONE (or -1) finishes. Anything else is an
    error: a bool, a float, a negative number, more than len(out), and
    an array (TypeError: the items are either returned or filled in).
    Such a work has no return annotation, or ``-> None`` or ``-> int``;
    keyword-only parameters together with an item type as return
    annotation are refused when the class is made. A source is
    ``def work(self, *, out: np.float32)``: len(out) is the number of
    items wanted, so there is no int parameter. A block without output
    ports has nothing to fill and is written in the returning form.
    The lengths are those of the classic work: len(x) == len(out) in a
    sync_block, len(out) * decim in a decim_block, len(out) // interp
    in an interp_block, plus history() - 1.

    general_work of a gr.basic_block only has the in-place form, since
    it must also say what it consumed::

        @gr.ports
        def general_work(self, a: np.float32, b: np.float32, *, out: np.float32):
            n = min(len(a), len(b), len(out))
            out[:n] = a[:n] + b[:n]
            self.consume_each(n)
            return n

    It is the classic general_work with its arguments spread out: the
    positional parameters are the input buffers, each with its own
    length; the keyword-only parameters are the output buffers;
    self.consume(i, n) or self.consume_each(n) report what was used;
    the return value is the number of items produced, with the rules
    above (None: all of len(out), or nothing in a block without
    outputs), and gr.WORK_CALLED_PRODUCE after self.produce(). forecast
    stays the block's own method. A general_work without keyword-only
    parameters is a block without output ports.

    One item per call: by default work gets the whole batch, so for a
    port of vectors a 2-D array with one row per vector, and code
    written for one vector (``x.max()``, ``np.fft.fft(x)``, ``x[1:3]``)
    may act on the wrong axis. ``@gr.ports(per_item=True)`` calls work
    once per item instead::

        class normalise(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "normalise")

            @gr.ports(per_item=True)
            def work(self, x: (np.complex64, 64)) -> (np.complex64, 64):
                return x / np.abs(x).max()      # x.shape == (64,)

    Every call gets one item of each input port: for a port of vectors
    a view of the input buffer of the item's shape, (64,) here; for a
    stream port a numpy scalar. It returns one item for the output
    port: an array of the item's shape (or what numpy.asarray() turns
    into one), or a scalar for a stream port; a tuple of such items for
    ``-> tuple[A, B]``; None for a block without outputs. The wrapper
    stores each result in the output buffer, with the 'same_kind' rule
    above. A result of another shape (a scalar for a vector port
    included: nothing is broadcast), of a type that does not cast, or
    None is an error that names the item's index within the call of
    the classic work. In a gr.decim_block work is called once per
    output item, and each input is the array of the next decim input
    items, of shape (decim,) + item shape. In a gr.interp_block work is
    called once per input item and returns interp items for each
    output, as an array of shape (interp,) + item shape. Returning
    gr.WORK_DONE from one call finishes: the items of the calls before
    it are produced, the item of that call is not, and the block ends
    when the scheduler calls it next. Only gr.WORK_DONE itself means
    that here, not -1, which may be an item. Not available with
    per_item: the in-place form (keyword-only parameters), sources
    (every call needs an item of some input), general_work, and blocks
    with history; these are TypeErrors when the class is made, the
    last a ValueError in work.

    per_item is the simple and slow form: Python runs once per item
    instead of once per batch. The wrapper itself adds about 0.5 us per
    item, and work then runs numpy on one item at a time. With vectors
    of 1024, 16 of them per call, that measured 7 times slower than the
    batched form for ``x * 2`` (19 us against 3 us per call) and 1.7
    times for an FFT. On a stream port every sample is one call of
    work and numpy arithmetic on single numbers is slow: about 1 us
    per sample, 2000 times slower than the batched form for ``x * 2``
    with 4096 samples per call. That is allowed, and fine for trying
    things out at low rates, but it is not for signals at a rate that
    matters: use per_item for ports of vectors.

    Sliding windows: ``@gr.ports(window=W, hop=H)`` on work of a
    gr.decim_block hands work frames of W consecutive input items, one
    frame every H items, and work returns one output item per frame.
    The block sets its own history and rate, so there is no
    set_history(), forecast() or index arithmetic to write, and the
    decim argument of the block is left out (it is H)::

        class frame_energy(gr.decim_block):
            def __init__(self):
                gr.decim_block.__init__(self, "frame_energy")

            @gr.ports(window=64, hop=16)
            def work(self, x: np.complex64) -> np.float32:
                return np.sum(np.abs(x) ** 2, axis=-1)      # x.shape == (frames, 64)

    The rules, with W = window and H = hop:

    - hop defaults to 1: a frame for every input item. Both are ints
      of at least 1. The block makes one output item per H input items
      (relative rate 1/H) whatever W is, and it is a gr.decim_block
      also for H = 1; on any other kind of block window= is a
      TypeError when the block is made.
    - Every input parameter is a read-only array of shape
      (frames, W) + item shape: x[j] is frame j, x[j, i] its item i,
      oldest first; for a port of gr.vector(np.float32, 8) the shape is
      (frames, W, 8). It is a strided view of the input buffer, not a
      copy: reduce it over axis 1, and copy what is kept after the call.
    - Which items: frame j of the stream ends with input item
      (j + 1) * H - 1. Its last H items are new, the W - H before them
      were in earlier frames. With H > W there is no overlap: frame j
      is the items j * H to j * H + W - 1 and the H - W after them are
      skipped. H = W cuts the stream into frames without overlap.
    - Start: the first frames reach back before the start of the
      stream, where GNU Radio's history puts zeros: frame 0 is W - H
      zeros and the first H items (no zeros if H >= W).
      skip_startup=True drops the frames that hold such zeros, the
      first ceil((W - H) / H); the first frame work gets is then the
      first W items of the stream if H divides W, and starts up to
      H - 1 items later if not. The dropped frames produce no output
      items.
    - End: only whole hops are handed over. A stream of N items gives
      N // H frames (less the dropped ones); the last N % H items, and
      with skip_startup a stream shorter than W, give nothing.
    - Several inputs: all get the same window and hop (a block has one
      history and one rate), and frame j of every input covers the same
      item numbers.
    - Outputs: the returning form only (one item per frame for every
      output port, None in a block without outputs); returning fewer
      items than frames leaves the other frames for the next call.
      With per_item=True work is called once per frame, with arrays of
      shape (W,) + item shape, and returns one item.
    - Tags are propagated as in any gr.decim_block: a tag on input
      item n arrives on output item round(n / H), which skip_startup
      does not shift. In work, frame j of a call ends with the item at
      self.nitems_read(0) + (j + 1) * H - 1 (starts with
      self.nitems_read(0) + j * H if H > W).
    - The history (max(W - H, 0) + 1) belongs to the decorator: calling
      set_history() in such a block is a ValueError in work. The
      keyword-only (in-place) form, general_work and blocks without
      inputs are refused when the class is made.

    Not supported: other arguments to the decorator (reserved).
    Message ports are declared as before.

    Cost: the returning form makes one copy per output port and call;
    the in-place form makes none and costs about as much as the
    classic work(self, input_items, output_items), which remains, and
    every decorated work can still be called that way.

    in_sig and out_sig may then be left out of __init__; if given, they
    must agree with the annotations, and a mapping must also give the
    ports the names of the parameters. The outputs of a work that
    returns its items have no names, unless out_sig is given as a
    mapping: out_sig={"power": np.float32}. What was found is available as
    ``type(blk).work.__gr_ports__`` (provisional).
    gr.basic_block takes its signatures from general_work in the same way.
    """
    per_item = kwargs.pop('per_item', False)
    window = dict((key, kwargs.pop(key)) for key in ('window', 'hop', 'skip_startup') if key in kwargs)
    if kwargs:
        raise TypeError("gr.ports: arguments ({}) are not supported yet; use a bare @gr.ports".format(
            ', '.join(sorted(kwargs))))
    if not args:
        if type(per_item) is not bool:
            raise TypeError("gr.ports: per_item must be True or False, not {!r}".format(per_item))
        if window:
            _window_arguments(window.get('window'), window.get('hop'), window.get('skip_startup', False))
            return functools.partial(_ports_work, per_item=per_item, **window)
        return functools.partial(_ports_work, per_item=per_item) if per_item else _ports_work
    if len(args) != 1:
        raise TypeError("gr.ports: arguments are not supported yet; use a bare @gr.ports")
    return _ports_work(args[0], per_item, **window)


def _same_signature(sig, types):
    if type(sig) is py_io_signature:
        gr_sig = sig.gr_io_signature()
        return (gr_sig.min_streams() == gr_sig.max_streams() == len(types) and
                tuple(sig.port_types(len(types))) == types)
    return tuple(numpy.dtype(t) for t in (sig or ())) == types


def _block_signatures(blk, name, in_sig, out_sig, method='work'):
    """
    Give the io signatures to make blk with: those passed to __init__,
    or those of a work method (general_work in a basic_block) decorated
    with gr.ports. A signature that is left out of a block with a
    classic work means "no ports", as None does; leaving out both is a
    TypeError if the class defines that work, and "no ports" if not.
    """
    info = getattr(getattr(type(blk), method), '__gr_ports__', None)
    if method == 'work':
        if getattr(type(blk).general_work, '__gr_ports__', None) is not None:
            raise TypeError("{} '{}': gr.ports is on general_work, which only a gr.basic_block calls; a "
                            "gr.{} calls work".format(type(blk).__name__, name, _block_kind(blk)))
    elif info is not None and not info._fn.__name__ == 'general_work':
        raise TypeError("{} '{}': the general_work decorated with gr.ports must be a function named "
                        "general_work, not {}()".format(type(blk).__name__, name, info._fn.__qualname__))
    if info is None:
        if in_sig is _UNSET and out_sig is _UNSET and _defined_below_gateway(type(blk), method):
            # The class has its own classic work: leaving out both signatures is
            # a forgotten argument or a forgotten decorator, not "no ports".
            raise TypeError("{0} '{1}': in_sig and out_sig are missing, and {2}() is not decorated with "
                            "gr.ports. Pass in_sig and out_sig (None for no ports), or decorate {2}() "
                            "with @gr.ports".format(type(blk).__name__, name, method))
        return (None if in_sig is _UNSET else in_sig,
                None if out_sig is _UNSET else out_sig)

    spec = info._spec or info._resolve()
    if info._window is not None and not isinstance(blk, decim_block):
        raise TypeError("{} '{}': gr.ports(window=...) is on work of a gr.{}, but it makes one output item "
                        "per hop input items, which is a gr.decim_block: derive the class from "
                        "gr.decim_block (decim is the hop then, and is left out)".format(
                            type(blk).__name__, name, _block_kind(blk)))
    signatures = []
    # The outputs of a function that returns its items have no names of
    # their own: a mapping given as out_sig may name them.
    for which, given, types, names, named in (('in_sig', in_sig, spec.in_types, spec.in_names, True),
                                              ('out_sig', out_sig, spec.out_types, spec.out_names, spec.in_place)):
        if given is not _UNSET:
            plain, given_names = _split_signature(given, "{} '{}': {}".format(type(blk).__name__, name, which))
            if not _same_signature(plain, types):
                raise ValueError("{} '{}': {}={!r} differs from the ports that gr.ports found on {}(): [{}]. "
                                 "Leave {} out, or make them agree".format(
                                     type(blk).__name__, name, which, given, info._fn.__qualname__,
                                     ', '.join(str(t) for t in types), which))
            if not named:
                names = given_names or ()
            elif given_names is not None and given_names != names:
                raise ValueError("{} '{}': {} names its ports {}, but the parameters of {}() name them {}. "
                                 "Leave {} out, or make them agree".format(
                                     type(blk).__name__, name, which, ', '.join(given_names),
                                     info._fn.__qualname__, ', '.join(names), which))
        signatures.append(dict(zip(names, types)) if names else list(types))
    return signatures


def _reject_ports(work, what):
    if getattr(work, '__gr_ports__', None) is not None:
        raise TypeError("{}: gr.ports is on work, but a gr.basic_block calls general_work. Decorate "
                        "general_work (outputs as keyword-only parameters; it must report what it "
                        "consumed on each input), or use gr.sync_block, gr.decim_block or "
                        "gr.interp_block".format(what))


########################################################################
# Guard for the methods that the scheduler calls by name
########################################################################


def _class_attribute(block, name):
    """
    Look `name` up as `getattr(block, name)` does, but skip the block's
    own attributes: the method the class defines, bound to the block.
    """
    cls = type(block)
    for klass in cls.__mro__:
        if name in vars(klass):
            attr = vars(klass)[name]
            get = getattr(type(attr), "__get__", None)
            return attr if get is None else get(attr, block, cls)
    raise AttributeError(name)


class _guarded_callback(object):
    """
    Stands in for start(), stop() or a message handler of a Python block
    while the block belongs to a gr.top_block(raise_block_errors=True).

    block_gateway (C++) calls these three by name, straight from the
    block's scheduler thread: there is no Python function in between
    that could catch what they raise. So the top block puts one of these
    objects into the block's own attributes, under the method's name,
    and takes it out again afterwards.

    Only the call made by the scheduler is guarded. That call is the
    outermost Python frame of its thread. A call made from Python code,
    such as self.stop() in work(), has a caller frame, and goes straight
    through: the exception belongs to that caller.

    The block is held by weak reference, so that the block and this
    object do not form a reference cycle.
    """

    def __init__(self, block, name, what, failed, saved):
        self._block = weakref.ref(block)
        self.__name__ = name
        self._what = what
        self._failed = failed
        self._saved = saved

    def __call__(self, *args):
        block = self._block()
        if block is None:
            raise ReferenceError("the block of this method is gone")
        if self._saved:
            target = self._saved[0]
        else:
            target = _class_attribute(block, self.__name__)
        if block._block_error_sink is None or sys._getframe().f_back is not None:
            return target(*args)
        if block._block_error_failed and self._what.startswith("message handler"):
            # a block that failed takes no more messages
            return None
        try:
            return target(*args)
        except Exception as exc:
            if not block._hand_over_block_error(exc, self._what):
                raise
            return self._failed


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
    gr.decim_block, gr.interp_block, gr.msg_block, gr.tagged_stream_block).
    The port exists once the __init__ of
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

    See ``gr.pdu_handler()`` for a handler of PDUs, and ``gr.MessageIn``
    for ports declared as attributes of the class, which gives each port
    an object: blk.freq.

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
      numpy.typing.NDArray[numpy.float32], gr.Array[numpy.float32], and
      with a shape gr.Array[numpy.float32, (4, 4)], see gr.Array), PDUs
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

    A block that doubles the numbers it is sent, run on two messages by
    gr_unittest.run_block():

        >>> from gnuradio import gr_unittest
        >>> class doubler(gr.msg_block):
        ...     msg_outputs = ["out"]
        ...     @gr.msg_handler("in", convert=True)
        ...     def handle(self, value):
        ...         self.publish("out", 2 * value)
        >>> blk = doubler()
        >>> blk.message_ports_in(), blk.message_ports_out()
        (#(system in), #(out))
        >>> result = gr_unittest.run_block(blk, messages={"in": [1, 2.5]})
        >>> result.messages
        {'out': [2, 5]}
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
    An array type with a shape, gr.Array[np.float32, (4, 8)], gives the
    port the type gr.PDU[numpy.float32, (4, 8)]: data arrives in the shape
    that the metadata of the PDU names, see gr.PDU.

    Raises TypeError if port is not a str (as when the parentheses are left
    out: write @gr.pdu_handler("pdus")) or if what is decorated is no
    function, and ValueError if the name is empty.

        >>> from gnuradio import gr_unittest
        >>> class pdu_lengths(gr.msg_block):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.seen = []
        ...     @gr.pdu_handler("pdus")
        ...     def handle(self, meta, data):
        ...         self.seen.append((meta, data.dtype.name, data.tolist()))
        >>> blk = pdu_lengths()
        >>> pdu = pmt.cons(pmt.to_pmt({"id": 7}), pmt.init_u8vector(3, [1, 2, 3]))
        >>> result = gr_unittest.run_block(blk, messages={"pdus": [pdu]})
        >>> blk.seen
        [({'id': 7}, 'uint8', [1, 2, 3])]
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
        # the shape of gr.Array[dtype, shape], which a PDU has in its metadata
        shape = getattr(data, 'shape', None)
        parameters = (dtype,) if meta is None or meta.unknown else (dtype, meta.declared)
        if shape is not None:
            parameters += (shape,)
        spec = _msg_types.compile_type(_msg_types.PDU[parameters])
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


def _check_port_attributes(cls, early=False):
    """
    The message ports that cls declares with gr.MessageIn and
    gr.MessageOut, as _port_attributes.declared() gives them. Raises
    TypeError if msg_outputs, or the annotation of a method that
    gr.msg_handler() or gr.pdu_handler() makes the handler of such a port,
    gives one of them another type. early: the class is being defined, and
    what can't be told yet is left for the time a block is constructed.
    """
    inputs, outputs = _port_attributes.declared(cls)
    if outputs:
        try:
            types = _declared_msg_output_types(cls)
        except TypeError:
            if not early:
                raise
            types = {}
        for port, spec in types.items():
            attribute = outputs.get(port)
            if attribute is not None and attribute._spec is not None and \
                    not _port_attributes._same_type(spec, attribute._spec):
                raise TypeError(
                    "%s: the message port '%s' is declared with %s by %s and with %s by msg_outputs. Declare it "
                    "once, or with the same type" % (cls.__name__, port, attribute._spec.text,
                                                     attribute._declaration_text(), spec.text))
    if inputs:
        try:
            table = _msg_handler_table(cls)
        except ValueError:
            if not early:
                raise
            table = ()
        for port, name, mode, function in table:
            attribute = inputs.get(port)
            if attribute is not None and port in getattr(function, '__gr_msg_attributes__', ()):
                # the handler of the gr.MessageIn itself
                _port_attributes._check_not_pdu(function, attribute)
                continue
            if attribute is None or attribute._spec is None or mode is None:
                continue
            if early and any(isinstance(annotation, str) for annotation in
                             _msg_types.annotations(function, 2 if mode == _CONVERT_PDU else 1)):
                continue
            port_type = _handler_types(function, mode, None if early else cls)[1]
            if port_type is not None and not _port_attributes._same_type(port_type, attribute._spec):
                raise TypeError(
                    "%s: the message port '%s' is declared with %s by %s and with %s by the annotation of its "
                    "handler %s. Declare the type once, or the same twice" % (
                        cls.__name__, port, attribute._spec.text, attribute._declaration_text(), port_type.text,
                        name))
    return inputs, outputs


########################################################################
# The guts that make this into a gr block
########################################################################


def _block_name(block, name):
    """
    Return the name to give to a block: the name passed by the user or,
    if there is none, the name of the class of the block.
    """
    if name is None:
        return type(block).__name__
    # bytes is accepted for backward compatibility only
    if not isinstance(name, (str, bytes)):
        raise TypeError(
            "{0}: the block name must be a str (or None to use the class "
            "name), not {1}; pass in_sig and out_sig after the name or as "
            "keyword arguments".format(type(block).__name__, type(name).__name__))
    return name


def _missing_argument(cls, arg):
    """
    Message of the TypeError for a required argument that had to be
    given a default value because it follows the optional block name.
    """
    return "{0}.__init__() missing 1 required positional argument: '{1}'".format(cls.__name__, arg)


def _missing_arguments(blk_class, names):
    """The TypeError Python raises for missing required arguments."""
    quoted = ["'{}'".format(n) for n in names]
    if len(quoted) > 2:
        listed = ', '.join(quoted[:-1]) + ', and ' + quoted[-1]
    else:
        listed = ' and '.join(quoted)
    return TypeError("{}__init__() missing {} required positional argument{}: {}".format(
        blk_class + '.' if sys.version_info >= (3, 10) else '', len(quoted),
        's' if len(quoted) > 1 else '', listed))


class gateway_block(object):
    """
    The base class of the blocks written in Python. Subclass basic_block,
    sync_block, decim_block or interp_block, not this class.

    A Python block has a C++ block, its attribute 'gateway', which is what
    a flowgraph runs. The C++ block calls the Python object to do the work,
    and the Python object passes on to the C++ block what it does not
    define itself, see __getattr__().

    A block overrides:

    work(input_items, output_items): the signal processing of a sync, decim
    or interp block.

    general_work(input_items, output_items): the same for a basic_block.

    forecast(noutput_items, ninputs): optionally, in a basic_block, the
    number of input items needed for a number of output items.

    start(), stop(): optionally, what to do when the flowgraph starts and
    stops.

    A block calls, among others, these methods of its C++ block:

    consume(which_input, how_many_items), consume_each(how_many_items): in
    general_work(), say how many input items were used.

    produce(which_output, how_many_items): in general_work(), say how many
    items were written to one output.

    set_history(n), history(): make each call of work() see the n - 1
    input items before the new ones.

    nitems_read(which_input), nitems_written(which_output): the number of
    items consumed and produced so far.

    add_item_tag(which_output, offset, key, value),
    get_tags_in_window(which_input, start, end),
    get_tags_in_range(which_input, start, end): stream tags.

    message_port_register_in(port), message_port_register_out(port),
    message_port_pub(port, msg) and set_msg_handler(port, handler):
    messages.

    name(), unique_id(), set_output_multiple(n),
    set_tag_propagation_policy(policy), and the attribute logger.

    This block passes its input on and tags the negative items:

        >>> class mark_negative(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "mark_negative", [numpy.float32], [numpy.float32])
        ...     def work(self, input_items, output_items):
        ...         n = len(output_items[0])
        ...         output_items[0][:] = input_items[0]
        ...         for i in numpy.flatnonzero(input_items[0] < 0):
        ...             self.add_item_tag(0, self.nitems_written(0) + int(i), pmt.intern("negative"), pmt.PMT_T)
        ...         return n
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
        ...         self.data, self.tags = [], []
        ...     def work(self, input_items, output_items):
        ...         n = len(input_items[0])
        ...         self.data.extend(input_items[0].tolist())
        ...         for tag in self.get_tags_in_window(0, 0, n):
        ...             self.tags.append((tag.offset, pmt.to_python(tag.key)))
        ...         return n
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, -2, 3, -4]), mark_negative(), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [1.0, -2.0, 3.0, -4.0]
        >>> snk.tags
        [(1, 'negative'), (3, 'negative')]

    A flowgraph does not keep the Python object of a block alive: keep a
    reference to each Python block for as long as the flowgraph is used.

    Attributes:

    gateway (gr.block_gateway): the C++ block.

    msg_handlers (dict): the message handlers set with set_msg_handler().

    Mistakes in a derived class that would only show once the flowgraph
    runs, as an error logged from a scheduler thread, are reported
    early as a gr.BlockDefinitionWarning:

    - when the class is defined: work, general_work, forecast, start or
      stop defined with parameters that do not fit the call GNU Radio
      makes (work(input_items, output_items), general_work(input_items,
      output_items), forecast(noutput_items, ninputs), start(), stop()),
      and general_work defined where only work is called or vice versa;
    - when a block is created: no work (general_work for a
      gr.basic_block) at all, although the block has stream ports.

    Only what a class itself defines is reported, and only as a
    warning. To silence it:

        warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A container listed after the block class keeps its own self[key], iteration and >>.
        _connect_syntax._keep_mixin_methods(cls)
        try:
            messages = _definition_mistakes(cls)
        except Exception:
            messages = []
        for message in messages:
            _warn_block_definition(message, _in_class_creation)
        # The ports declared with gr.MessageIn and gr.MessageOut: what is wrong in the class itself
        if any(_port_attributes.declared(cls)):
            _port_attributes.check_names(cls, block_gateway)
            _check_port_attributes(cls, early=True)

    # Weak reference to a top block that asked for the exceptions of this
    # block (gr.top_block(raise_block_errors=True)); None in all other cases.
    _block_error_sink = None

    # True once this block has handed an exception to that top block.
    _block_error_failed = False

    # The arrays of input and of output items that work() is running on, for
    # tags() and add_tag(); None when work() is not running.
    _work_items = None

    # What the block declared with in_tags and out_tags; None if it did not.
    _in_tags = None
    _out_tags = None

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

    def __init__(self, name=None, in_sig=None, out_sig=None, block_type=None, in_tags=None, out_tags=None):
        """
        Args:

        name (str): block name. Optional: if omitted or None, the name of
        the class of the instance, type(self).__name__, is used.

        in_sig (gr.py_io_signature): input port signature; None for no ports

        out_sig (gr.py_io_signature): output port signature; None for no ports

        block_type: gr.GW_BLOCK_GENERAL, gr.GW_BLOCK_SYNC,
        gr.GW_BLOCK_DECIM or gr.GW_BLOCK_INTERP (required); the subclasses
        pass it.

        in_tags, out_tags: the stream tags the block needs and those it
        adds, see gr.declared_tags; None for a block that does not say.

        A signature can also be a sequence of numpy types, one for each
        port, or None or an empty sequence for no ports. A subclass must
        call the __init__ of its base class before it uses any other
        method of the block.

            >>> class demo(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         return len(input_items[0])
            >>> blk = demo("demo", [numpy.float32, numpy.float32], None)
            >>> list(blk.in_sig())
            [dtype('float32'), dtype('float32')]
            >>> list(blk.out_sig())
            []
        """
        if block_type is None:
            raise TypeError(_missing_argument(gateway_block, 'block_type'))
        name = _block_name(self, name)
        if in_tags is not None or out_tags is not None:
            _declared_tags._declare_block(self, in_tags, out_tags)

        self._decim = 1
        self._interp = 1
        self._block_type = block_type

        # Normalize the many Python ways of saying 'nothing' to '()'
        in_sig = in_sig or ()
        out_sig = out_sig or ()

        # A mapping names its ports: {"iq": numpy.complex64}
        what = "{} '{}'".format(type(self).__name__, name)
        in_sig, in_names = _split_signature(in_sig, what + ': in_sig')
        out_sig, out_names = _split_signature(out_sig, what + ': out_sig')

        # Backward compatibility: array of type strings -> py_io_signature
        if type(in_sig) is py_io_signature:
            self.__in_sig = in_sig
        else:
            self.__in_sig = _make_io_signature(self, name, "in_sig", in_sig)
        if type(out_sig) is py_io_signature:
            self.__out_sig = out_sig
        else:
            self.__out_sig = _make_io_signature(self, name, "out_sig", out_sig)

        try:
            message = _instantiation_mistake(
                self, block_type, self.__in_sig, self.__out_sig)
        except Exception:
            message = None
        if message is not None:
            _warn_block_definition(
                message,
                lambda frame: (frame.f_code.co_name == '__init__' and
                               _first_argument(frame) is self))

        gr_in_sig = self.__in_sig.gr_io_signature()
        gr_out_sig = self.__out_sig.gr_io_signature()

        # work() receives lists that know the names, unless it is a
        # gr.ports function, which gets each buffer as a parameter.
        self._gr_named_items = None
        if in_names or out_names:
            method = 'general_work' if block_type == gr.GW_BLOCK_GENERAL else 'work'
            if getattr(getattr(type(self), method, None), '__gr_ports__', None) is None:
                self._gr_named_items = (
                    _named_items_class(in_names, 'input', what + ': in_sig') if in_names else None,
                    _named_items_class(out_names, 'output', what + ': out_sig') if out_names else None)
        self._gr_port_names = (in_names or (None,) * gr_in_sig.min_streams(),
                               out_names or (None,) * gr_out_sig.min_streams())

        self.gateway = block_gateway(self, name, gr_in_sig, gr_out_sig)

        self.msg_handlers = {}

        # The handlers declared with @msg_handler and @pdu_handler. C++ looks
        # the handler up by name on this object, as for set_msg_handler().
        attribute_inputs, attribute_outputs = _check_port_attributes(type(self))
        for port, name, mode, function in _msg_handler_table(type(self)):
            port_id = pmt.intern(port)
            spec = None
            attribute = attribute_inputs.pop(port, None)
            if port in getattr(function, '__gr_msg_attributes__', ()):
                # the handler of a gr.MessageIn: the type is that of the port
                attribute = attribute or function.__gr_msg_attributes__[port]
                attribute._check_annotation(function, _msg_types.handler_spec(function, type(self))[0])
                spec = attribute._compiled
                if spec.raw:
                    mode = spec = None
                elif spec.unknown:
                    mode, spec = _CONVERT_PYTHON, None
            elif mode is not None:
                # what the annotations of the handler say of the messages
                spec, port_type = _handler_types(function, mode, type(self))
                if spec is not None and spec.raw:
                    mode = spec = None
                if port_type is not None:
                    _msg_types.set_port_type(self, 'input', port, port_type)
            if attribute is not None and attribute._spec is not None:
                _msg_types.set_port_type(self, 'input', port, attribute._spec)
            self.gateway.message_port_register_in(port_id)
            if mode is None:
                self.gateway.set_msg_handler_pybind(port_id, name)
                self.msg_handlers[port_id] = getattr(self, name)
                called = name
            else:
                # What C++ calls is a function that converts the message and
                # calls the method. It is an attribute of this object under
                # a name no method can have.
                handler = _converting_handler(self, port, name, mode, spec)
                setattr(self, handler.__name__, handler)
                self.gateway.set_msg_handler_pybind(port_id, handler.__name__)
                self.msg_handlers[port_id] = handler
                called = handler.__name__
            # for raise_block_errors: the name C++ calls, which need not be
            # the __name__ of the handler, and the method to name in errors
            self.__dict__.setdefault('_declared_handler_names', {})[called] = name

        # The output message ports declared on the class with msg_outputs
        declared = _declared_msg_outputs(type(self))
        if declared:
            for port in declared:
                self.gateway.message_port_register_out(port)
            # those that __init__() of a derived class may register once more
            self._msg_outputs_declared = set(declared)
            for port, spec in _declared_msg_output_types(type(self)).items():
                _msg_types.set_port_type(self, 'output', port, spec)

        # The ports declared with gr.MessageIn that have no handler, and those of gr.MessageOut
        for port, attribute in attribute_inputs.items():
            self.gateway.message_port_register_in(pmt.intern(port))
            if attribute._spec is not None:
                _msg_types.set_port_type(self, 'input', port, attribute._spec)
        for port, attribute in attribute_outputs.items():
            if port not in declared:
                self.gateway.message_port_register_out(port)
                self.__dict__.setdefault('_msg_outputs_declared', set()).add(port)
            if attribute._spec is not None:
                _msg_types.set_port_type(self, 'output', port, attribute._spec)

    def __getattr__(self, name):
        """
        Pass-through member requests to the C++ object.

        Python calls this for an attribute that the block object and its
        classes do not have. The attribute is then taken from the C++
        block, self.gateway, so that the methods of the C++ block can be
        called on the Python block. What the Python class defines comes
        first: work(), start(), stop(), forecast() and set_msg_handler()
        are the Python methods.

            >>> class demo(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = input_items[0]
            ...         return len(output_items[0])
            >>> blk = demo("demo", [numpy.float32], [numpy.float32])
            >>> blk.name()
            'demo'
            >>> blk.set_history(4)
            >>> blk.history(), blk.gateway.history()
            (4, 4)
            >>> blk.no_such_method()
            Traceback (most recent call last):
                ...
            AttributeError: 'gnuradio.gr.gr_python.block_gateway' object has no attribute 'no_such_method'
        """
        if not hasattr(self, "gateway"):
            raise RuntimeError(
                "{0}: invalid state -- did you forget to call {0}.__init__ in "
                "a derived class?".format(self.__class__.__name__))
        return getattr(self.gateway, name)

    def __repr__(self):
        """
        Return a representation of the block useful for debugging
        """
        try:
            # Not self.gateway: before __init__ has run, that ends in __getattr__
            gateway = self.__dict__["gateway"]
            details = "{!r} (id {}".format(gateway.name(), gateway.unique_id())
            if gateway.alias_set():
                details += ", alias {!r}".format(gateway.alias())
            cls = type(self)
            return "<{}.{} {})>".format(cls.__module__, cls.__qualname__, details)
        except Exception:
            return object.__repr__(self)

    def to_basic_block(self):
        """
        Makes this block connectable by hier/top block python

        Returns the C++ block. connect() and msg_connect() call it for
        their arguments, so a Python block is passed to them as it is.

            >>> class demo(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = input_items[0]
            ...         return len(output_items[0])
            >>> blk = demo("demo", [numpy.float32], [numpy.float32])
            >>> blk.to_basic_block() is blk.gateway
            True
        """
        return self.gateway.to_basic_block()

    # block[port] and >> for connect(), see connect_syntax.py. These are looked up on the class, so
    # __getattr__ above does not find those of the C++ block. A block is not iterable.
    __getitem__ = _connect_syntax._getitem
    __iter__ = None
    __rshift__ = _connect_syntax._rshift
    __rrshift__ = _connect_syntax._rrshift

    def fixed_rate_noutput_to_ninput(self, noutput_items):
        """
        Return the number of input items that a sync, decim or interp block
        is given to produce noutput_items output items: noutput_items times
        the decimation, divided by the interpolation, plus history() - 1.

            >>> def work(self, input_items, output_items):
            ...     return 0
            >>> class sync(gr.sync_block):
            ...     work = work
            >>> class decim(gr.decim_block):
            ...     work = work
            >>> class interp(gr.interp_block):
            ...     work = work
            >>> sync("s", [numpy.float32], [numpy.float32]).fixed_rate_noutput_to_ninput(8)
            8
            >>> decim("d", [numpy.float32], [numpy.float32], 4).fixed_rate_noutput_to_ninput(8)
            32
            >>> interp("i", [numpy.float32], [numpy.float32], 4).fixed_rate_noutput_to_ninput(8)
            2
        """
        return int((noutput_items * self._decim / self._interp) + self.gateway.history() - 1)

    def handle_forecast(self, noutput_items, ninputs):
        """
        This is the handler function for forecast calls from
        block_gateway in c++ across pybind11 wrappers

        It returns what forecast() returns; override forecast(), not this
        method.

            >>> class demo(gr.basic_block):
            ...     def general_work(self, input_items, output_items):
            ...         return 0
            >>> demo("demo", [numpy.float32], [numpy.float32]).handle_forecast(8, 1)
            [8]
        """
        if self._block_error_sink is not None:
            return self._guarded_forecast(noutput_items, ninputs)

        ninput_items_required = self.forecast(noutput_items, ninputs)

        if type(ninput_items_required) is not list or len(ninput_items_required) < ninputs:
            _check_forecast_result(self, ninput_items_required, ninputs)
        else:
            for nitems in ninput_items_required:
                if type(nitems) is not int:
                    _check_forecast_result(self, ninput_items_required, ninputs)
                    break

        return ninput_items_required

    def _guarded_forecast(self, noutput_items, ninputs):
        """
        Do what handle_forecast does, for a block whose top block was
        made with raise_block_errors=True.
        """
        if not self._block_error_failed:
            try:
                ninput_items_required = self.forecast(noutput_items, ninputs)
                if type(ninput_items_required) is not list or len(ninput_items_required) < ninputs:
                    _check_forecast_result(self, ninput_items_required, ninputs)
                else:
                    for nitems in ninput_items_required:
                        if type(nitems) is not int:
                            _check_forecast_result(self, ninput_items_required, ninputs)
                            break
                return ninput_items_required
            except Exception as exc:
                if not self._hand_over_block_error(exc, "forecast"):
                    raise
        # Ask for nothing: the scheduler then calls general_work, which
        # ends this block's thread (see _guarded_work).
        return [0] * ninputs

    def forecast(self, noutput_items, ninputs):
        """
        Return how many input items the block needs on each input to
        produce noutput_items output items, as a list with one number for
        each of the ninputs connected inputs. The scheduler asks this before
        it calls the work function.

        This is the default implementation, which asks for
        noutput_items + history() - 1 items on every input. A basic_block
        whose output is not as long as its input overrides it; decim_block
        and interp_block have their own.

            >>> class demo(gr.basic_block):
            ...     def general_work(self, input_items, output_items):
            ...         return 0
            >>> blk = demo("demo", [numpy.float32, numpy.float32], [numpy.float32])
            >>> blk.forecast(8, 2)
            [8, 8]
            >>> blk.set_history(3)
            >>> blk.forecast(8, 2)
            [10, 10]

        A block that needs two input items for an output item:

            >>> class pair_block(demo):
            ...     def forecast(self, noutput_items, ninputs):
            ...         return [2 * noutput_items] * ninputs
            >>> pair_block("pairs", [numpy.float32], [numpy.float32]).forecast(8, 1)
            [16]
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
        """
        This is the handler function for general_work calls from
        block_gateway in c++ across pybind11 wrappers

        It makes numpy arrays of the input and output buffers and calls
        general_work() for a basic_block; for the other blocks it calls
        work() and then consume_items() with the value work() returned.
        Override work() or general_work(), not this method.
        """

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

        named = self._gr_named_items
        if named is not None:
            if named[0] is not None:
                ii = named[0](ii)
            if named[1] is not None:
                oo = named[1](oo)

        # tags() and add_tag() count from the first item of these arrays
        self._work_items = (ii, oo)
        try:
            if self._block_error_sink is not None:
                return self._guarded_work(ii, oo)

            if self._block_type != gr.GW_BLOCK_GENERAL:
                r = self.work(ii, oo)
                if type(r) is not int:
                    _check_work_result(self, "work", r)
                self.consume_items(r)
            else:
                r = self.general_work(ii, oo)
                if type(r) is not int:
                    _check_work_result(self, "general_work", r)
        finally:
            self._work_items = None

        return r

    def _guarded_work(self, ii, oo):
        """
        Do what handle_general_work does with work(), for a block whose
        top block was made with raise_block_errors=True: an exception
        goes to that top block instead of into the scheduler thread.
        """
        if self._block_error_failed:
            # forecast, start or a message handler failed before
            return -1
        try:
            if self._block_type != gr.GW_BLOCK_GENERAL:
                r = self.work(ii, oo)
                if type(r) is not int:
                    _check_work_result(self, "work", r)
                self.consume_items(r)
            else:
                r = self.general_work(ii, oo)
                if type(r) is not int:
                    _check_work_result(self, "general_work", r)
        except Exception as exc:
            if not self._hand_over_block_error(exc, "work"):
                raise
            # WORK_DONE: this block's thread ends without the exception
            # crossing into C++; the top block stops the other blocks.
            return -1

        return r

    def _hand_over_block_error(self, exc, what):
        """
        Give an exception raised in `what` ("work", "forecast", "start",
        "stop" or "message handler <name>") to the top block that asked
        for it with raise_block_errors=True. Return False if there is no
        such top block: the exception then propagates into the scheduler
        thread, as it always did.

        Only Exception gets here. KeyboardInterrupt, SystemExit and other
        BaseExceptions are never handed over.
        """
        sink = self._block_error_sink
        top = sink() if sink is not None else None
        if top is None:
            return False
        name = self.name()
        where = "raised in {}() of block '{}' (id {})".format(
            what, name, self.unique_id())
        try:
            if hasattr(exc, "add_note"):  # Python >= 3.11
                exc.add_note(where)
            exc.block = self
        except Exception:
            pass  # an exception type that takes no attributes
        try:
            gr.logger(name).error("exception {}:\n{}".format(where, "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()))
        except Exception:
            pass
        self._block_error_failed = True
        top._block_failed(self, exc, what == "start")
        return True

    def _arm_block_errors(self, sink, reset=False):
        """
        Tie this block to the top block that the weak reference `sink`
        points to. `reset` forgets an earlier failure of this block.
        """
        if reset:
            self.__dict__.pop("_block_error_failed", None)
        self._block_error_sink = sink
        self._guard_callback("start", "start", False)
        self._guard_callback("stop", "stop", False)
        # first those of the decorators, which know the method behind the name
        for name, method in self.__dict__.get('_declared_handler_names', {}).items():
            self._guard_callback(name, "message handler " + method, None)
        for handler in list(self.msg_handlers.values()):
            self._guard_msg_handler(handler)

    def _disarm_block_errors(self, sink):
        """
        Undo _arm_block_errors, unless another top block has taken this
        block over.
        """
        own = self.__dict__
        if own.get("_block_error_sink") is not sink:
            return
        del own["_block_error_sink"]
        own.pop("_block_error_failed", None)
        for name, value in list(own.items()):
            if isinstance(value, _guarded_callback):
                if value._saved:
                    own[name] = value._saved[0]
                else:
                    del own[name]

    def _guard_msg_handler(self, handler):
        name = handler.__name__
        self._guard_callback(name, "message handler " + name, None)

    def _guard_callback(self, name, what, failed):
        """
        Put a _guarded_callback in front of the method `name`; `failed`
        is what it returns to C++ when the method raised.
        """
        own = self.__dict__
        if name in own:
            if isinstance(own[name], _guarded_callback):
                return
            # the block has its own attribute of that name: keep it
            saved = (own[name],)
        elif any(name in vars(klass) for klass in type(self).__mro__):
            saved = ()
        else:
            return
        own[name] = _guarded_callback(self, name, what, failed, saved)

    # For a type checker: the tags for a gr.tag_key[T] have a T as value
    @_typing.overload
    def tags(self, port: int = ..., *, key: '_tag_key[_T]',
             mismatch: str = ...) -> '_typing.List[_tag_utils.TypedWorkTag[_T]]':
        ...

    @_typing.overload
    def tags(self, port: int, key: '_tag_key[_T]',
             mismatch: str = ...) -> '_typing.List[_tag_utils.TypedWorkTag[_T]]':
        ...

    @_typing.overload
    def tags(self, port: int = ..., key: '_typing.Union[str, pmt.pmt_base, None]' = ...,
             mismatch: str = ...) -> '_typing.List[_tag_utils.WorkTag]':
        ...

    def tags(self, port=0, key=None, mismatch='raise'):
        """
        The stream tags on the items that work() or general_work() was
        called with on input port: a list of gr.WorkTag, sorted by offset.

            def work(self, input_items, output_items):
                for tag in self.tags(0):
                    tag.index                       # into input_items[0]
                    tag.offset, tag.key, tag.value  # absolute; Python values
                for tag in self.tags(0, key='rx_time'):
                    ...
                for tag in self.tags(0, key=gr.tag_keys.RX_TIME):
                    tag.value.full_secs             # a gr.time_tag

        index is where the tagged item is in input_items[port], whatever
        the rate of the block: input_items[port][tag.index] is the item at
        the absolute offset tag.offset. key and value are Python values, as
        pmt.to_python() gives them; tag.pmt_key and tag.pmt_value are the
        PMTs. See gr.WorkTag.

        Args:
            port: the number of the input
            key: only the tags with this key, a str, a symbol PMT or a
                gr.tag_key; all of them if None
            mismatch: what to do, if key is a gr.tag_key, about a tag
                whose value is not of the type of the key: 'raise' a
                TypeError, or 'skip' the tag

        With a gr.tag_key, such as gr.tag_key('packet_len', int), the tags
        are gr.TypedWorkTag: their value is of the type of the key, and was
        converted and checked in this call. A tag with this key that some
        other block gave a value of another type is a TypeError that says
        which block read it, on which input and at which offset, what the
        value was to be and what it is. With mismatch='skip', these tags are
        left out; with the name of the key, a str, they are read as they
        are.

        A block that was given in_tags reads the tags it declared there as
        with their gr.tag_key, if key is their name.

        These are the tags on the items that were not there in an earlier
        call. A block with a history of more than one item is also given
        the last history() - 1 items of before, and no tags for those. A tag
        is given again in the next call if its item is not consumed: if a
        sync block returns less than it was asked for, or general_work()
        consumes less than it got.

        Nothing changes about the tags that go downstream: with the default
        tag propagation policy, TPP_ALL_TO_ALL, all of these are still
        copied to every output by the scheduler.

        Raises a RuntimeError if called when work() is not running, as there
        are no input items then.

        This block notes the tags and the items they are on, and puts a
        tag of its own on each of these items in its output:

            >>> from gnuradio import gr_unittest
            >>> class echo_tags(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "echo_tags", [numpy.float32], [numpy.float32])
            ...         self.seen = []
            ...     def work(self, input_items, output_items):
            ...         for tag in self.tags(0):
            ...             item = float(input_items[0][tag.index])
            ...             self.seen.append((tag.offset, tag.key, tag.value, item))
            ...             self.add_tag(0, tag.index, "seen", item)
            ...         output_items[0][:] = input_items[0]
            ...         return len(output_items[0])
            >>> blk = echo_tags()
            >>> result = gr_unittest.run_block(blk, numpy.array([10, 20, 30, 40], dtype=numpy.float32),
            ...                                in_tags=[(1, "freq", 915e6), (3, "gain", {"db": 3})], tags=True)
            >>> blk.seen
            [(1, 'freq', 915000000.0, 20.0), (3, 'gain', {'db': 3}, 40.0)]
            >>> sorted((tag.offset, str(tag.key), str(tag.value)) for tag in result.tags)
            [(1, 'freq', '9.15e+08'), (1, 'seen', '20'), (3, 'gain', '((db . 3))'), (3, 'seen', '40')]
            >>> blk.tags(0)                 # doctest: +NORMALIZE_WHITESPACE
            Traceback (most recent call last):
                ...
            RuntimeError: tags(): there are input items only while work() or
            general_work() runs; use get_tags_in_range() elsewhere
        """
        items = self._work_items
        if items is None:
            raise RuntimeError("tags(): there are input items only while work() or "
                               "general_work() runs; use get_tags_in_range() elsewhere")
        ninputs = len(items[0])
        port = _index(port)
        if not 0 <= port < ninputs:
            raise IndexError("tags(): no input %d: work() was given %d input%s" % (
                port, ninputs, '' if ninputs == 1 else 's'))
        gateway = self.gateway
        # the first history() - 1 items are those before nitems_read()
        nhistory = gateway.history() - 1
        start = gateway.nitems_read(port)
        end = start + max(len(items[0][port]) - nhistory, 0)
        if key is None:
            found = gateway.get_tags_in_range(port, start, end)
        elif isinstance(key, _tag_key):
            found = gateway.get_tags_in_range(port, start, end, key._symbol)
            found.sort(key=_tag_offset)
            return self._typed_tags(port, key, found, start - nhistory, mismatch)
        elif self._in_tags is not None and isinstance(self._in_tags.typed(port, key), _tag_key):
            # a name that the block declared with in_tags: as the gr.tag_key
            key = self._in_tags.typed(port, key)
            found = gateway.get_tags_in_range(port, start, end, key._symbol)
            found.sort(key=_tag_offset)
            return self._typed_tags(port, key, found, start - nhistory, mismatch)
        else:
            found = gateway.get_tags_in_range(port, start, end, key)
        found.sort(key=_tag_offset)
        first = start - nhistory
        return [_tag_utils.WorkTag(tag.offset - first, tag) for tag in found]

    def _typed_tags(self, port, key, found, first, mismatch):
        """ The tags found for a gr.tag_key, with their values checked """
        if mismatch != 'raise' and mismatch != 'skip':
            raise ValueError("tags(): mismatch is 'raise' or 'skip', not %r" % (mismatch,))
        decode = key._codec.decode
        make = _tag_utils.TypedWorkTag
        tags = []
        for tag in found:
            try:
                value = decode(tag.value)
            except _tag_types.Mismatch:
                if mismatch == 'skip':
                    continue
                raise TypeError(
                    "tags(): block %r, input %d: %s, at offset %d; read it with key=%r, "
                    "or leave such tags out with mismatch='skip'" % (
                        self.gateway.name(), port, key._mismatch(tag.value), tag.offset,
                        key._name)) from None
            tags.append(make(tag.offset - first, tag, value))
        return tags

    # For a type checker: the value for a gr.tag_key[T] is a T
    @_typing.overload
    def add_tag(self, port: int, index: int, key: '_tag_key[_T]',
                value: '_typing.Union[_T, pmt.pmt_base]', srcid: _typing.Any = ...) -> None:
        ...

    @_typing.overload
    def add_tag(self, port: int, index: int, key: '_typing.Union[str, pmt.pmt_base]',
                value: _typing.Any, srcid: _typing.Any = ...) -> None:
        ...

    def add_tag(self, port, index, key, value, srcid=None):
        """
        Add a stream tag to the item that work() or general_work() writes to
        output_items[port][index].

            def work(self, input_items, output_items):
                ...
                self.add_tag(0, index, 'peak', 3.2)

        The absolute offset of the tag is nitems_written(port) + index. An
        index at or beyond the number of items that work() then returns, or
        general_work() produces, is not an error: the tag is on an item of a
        later call.

        Args:
            port: the number of the output
            index: where the item is in output_items[port]; not negative
            key: the key of the tag, a str, a symbol PMT or a gr.tag_key
            value: the value of the tag, a PMT or any Python value other than
                None that pmt.to_pmt() converts; with a gr.tag_key, a value
                of the type of the key
            srcid: what the tag is from, as value; none if None

        With a gr.tag_key, the value is checked before it is converted:

            PACKET_LEN = gr.tag_key('packet_len', int)
            self.add_tag(0, index, PACKET_LEN, 64)      # a TypeError for '64'

        A block that was given out_tags adds only the tags it declared
        there, by their name or their gr.tag_key, with a value of the type
        it declared: another key is a ValueError.

        This is add_item_tag() with an index in place of the offset, and
        adds to the tags that the tag propagation policy of the block has
        the scheduler copy from the inputs.

        Raises a RuntimeError if called when work() is not running, an
        IndexError if there is no such output, a ValueError if index is
        negative and a TypeError for what is no key, value or srcid.

        See tags() for an example that runs.
        """
        items = self._work_items
        if items is None:
            raise RuntimeError("add_tag(): there are output items only while work() or "
                               "general_work() runs; use add_item_tag() elsewhere")
        noutputs = len(items[1])
        port = _index(port)
        if not 0 <= port < noutputs:
            raise IndexError("add_tag(): no output %d: work() was given %d output%s" % (
                port, noutputs, '' if noutputs == 1 else 's'))
        index = _index(index)
        if index < 0:
            raise ValueError("add_tag(): index is %d: it counts from the first item of "
                             "output_items[%d], and can't be negative" % (index, port))
        gateway = self.gateway
        offset = gateway.nitems_written(port) + index
        if self._out_tags is not None:
            # only what was declared, and as the gr.tag_key it was declared with
            key = self._out_tags.checked(self, port, key, 'add_tag')
        if isinstance(key, _tag_key):
            try:
                if isinstance(value, pmt.pmt_base):
                    key._codec.decode(value)
                else:
                    value = key._codec.encode(value)
            except _tag_types.Mismatch:
                raise TypeError("add_tag(): block %r, output %d: %s" % (
                    gateway.name(), port, key._mismatch(value))) from None
            key = key._symbol
        if srcid is None:
            gateway.add_item_tag(port, offset, key, value)
        else:
            gateway.add_item_tag(port, offset, key, value, srcid)

    def general_work(self, *args, **kwargs):
        """general work to be overloaded in a derived class

        A basic_block defines general_work(self, input_items, output_items).
        The arguments are as for work(), except that each input array has
        all the items that are available on that input, which need not be
        as many as the output arrays have room for.

        general_work() says how many items of each input it has used, with
        self.consume(which_input, how_many_items) or, for the same number
        on all inputs, self.consume_each(how_many_items). It returns the
        number of items it has written to each output, or -1 when the block
        is done. A block that writes different numbers of items to its
        outputs calls self.produce(which_output, how_many_items) for each
        output and returns gr.WORK_CALLED_PRODUCE.

            >>> class copy(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "copy", [numpy.float32], [numpy.float32])
            ...     def general_work(self, input_items, output_items):
            ...         n = min(len(input_items[0]), len(output_items[0]))
            ...         output_items[0][:n] = input_items[0][:n]
            ...         self.consume_each(n)
            ...         self.produce(0, n)
            ...         return gr.WORK_CALLED_PRODUCE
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
            >>> tb = gr.top_block()
            >>> src, blk, snk = source([1, 2, 3]), copy(), sink()
            >>> tb.connect(src, blk, snk)
            >>> tb.run()
            >>> snk.data
            [1.0, 2.0, 3.0]

        See basic_block for a block that returns the number of items.
        Without an override, a NotImplementedError is raised.
        """
        raise NotImplementedError(
            "{}: general work not implemented; every {} must define "
            "general_work(self, input_items, output_items){}".format(
                _describe(self), _block_kind(self),
                " (it defines work(), which only a sync_block, decim_block or interp_block uses)"
                if type(self).work is not gateway_block.work else ""))

    def work(self, *args, **kwargs):
        """work to be overloaded in a derived class

        A sync_block, decim_block or interp_block defines
        work(self, input_items, output_items). The flowgraph calls it, in
        the thread of the block, whenever there is input to process and
        room for output.

        Args:

        input_items (list): one numpy array for each connected input, with
        the items to process.

        output_items (list): one numpy array for each connected output, to
        write the results to. All have the same length, which is the
        largest number of items the block may produce in this call.

        The arrays have the types of the signatures of the block; for a
        port with vectors as items they have the shape (items, vector
        length). In a sync_block an input array has as many items as an
        output array, in a decim_block decim times as many, in an
        interp_block one for every interp items of an output array. After
        set_history(n) there are n - 1 more, the items before the new ones.

        The arrays are the buffers of the flowgraph, not copies. Results
        are written into the output arrays, as in output_items[0][:] = x;
        assigning output_items[0] = x has no effect. Copy what is to be
        kept from an input array, it is reused after work() has returned.

        work() returns the number of items it has written to each output,
        which may be less than the length of the output arrays; the input
        items that belong to them are consumed. It returns -1,
        gr.WORK_DONE, when the block is done: a source that does so ends
        the flowgraph.

            >>> class difference(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "difference", [numpy.float32], [numpy.float32])
            ...         self.set_history(2)
            ...     def work(self, input_items, output_items):
            ...         n = len(output_items[0])
            ...         x = input_items[0]              # n + 1 items: one old, n new
            ...         output_items[0][:] = x[1:] - x[:-1]
            ...         return n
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
            >>> tb = gr.top_block()
            >>> src, blk, snk = source([1, 4, 9, 16]), difference(), sink()
            >>> tb.connect(src, blk, snk)
            >>> tb.run()
            >>> snk.data
            [1.0, 3.0, 5.0, 7.0]

        The first item of the history is zero when the flowgraph starts.
        Without an override, a NotImplementedError is raised.
        """
        raise NotImplementedError(
            "{}: work not implemented; every {} must define "
            "work(self, input_items, output_items){}".format(
                _describe(self), _block_kind(self),
                " (it defines general_work(), which only a basic_block uses)"
                if type(self).general_work is not gateway_block.general_work else ""))

    def start(self):
        """
        Called when the flowgraph is started, before the first call of the
        work function. Override it to open a device or a file, or to reset
        the state of the block, and return True.

            >>> class source(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "source", None, [numpy.float32])
            ...         self.calls = []
            ...     def start(self):
            ...         self.calls.append("start")
            ...         return True
            ...     def stop(self):
            ...         self.calls.append("stop")
            ...         return True
            ...     def work(self, input_items, output_items):
            ...         self.calls.append("work")
            ...         return -1
            >>> class sink(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
            ...     def work(self, input_items, output_items):
            ...         return len(input_items[0])
            >>> tb = gr.top_block()
            >>> src, snk = source(), sink()
            >>> tb.connect(src, snk)
            >>> tb.run()
            >>> src.calls
            ['start', 'work', 'stop']
        """
        return True

    def stop(self):
        """
        Called when the flowgraph has come to an end, after it was stopped
        or has finished by itself. Override it to release what start() has
        taken, and return True. See start() for an example.

            >>> gr.sync_block("demo", None, None).stop()
            True
        """
        return True

    def in_sig(self):
        """
        Return the input signature of the block, a py_io_signature.

            >>> class demo(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         return len(output_items[0])
            >>> blk = demo("demo", [numpy.float32, numpy.complex64], [numpy.int16])
            >>> list(blk.in_sig())
            [dtype('float32'), dtype('complex64')]
        """
        return self.__in_sig

    def out_sig(self):
        """
        Return the output signature of the block, a py_io_signature.

            >>> class demo(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         return len(output_items[0])
            >>> blk = demo("demo", [numpy.float32, numpy.complex64], [numpy.int16])
            >>> list(blk.out_sig())
            [dtype('int16')]
        """
        return self.__out_sig

    def input_names(self):
        """
        The names of the input stream ports: a tuple with one entry per
        port, in port order, which is the name (str) or None for a port
        without name. Ports have names if in_sig was given as a mapping
        or if work is a gr.ports function. A signature with a variable
        number of ports has no names and gives one None per port that
        must be connected.
        """
        return self._gr_port_names[0]

    def output_names(self):
        """
        The names of the output stream ports; see input_names.
        """
        return self._gr_port_names[1]

    # blk.inputs[0].dtype, blk.outputs[0].vlen: the stream ports
    inputs = _stream_ports_attribute('input')
    outputs = _stream_ports_attribute('output')

    def set_msg_handler(self, which_port, handler_function):
        """
        Set the method that is called for each message that arrives at a
        message input port.

        Args:

        which_port (PMT symbol or str): the port, registered before with
        message_port_register_in(): a symbol PMT, or its name as a str.

        handler_function: a method of this block that takes the message, a
        PMT, as its argument.

        The handler is called in the thread of the block, as the method of
        the block that has the name of handler_function: give it a method
        of the block itself, not a function, a lambda or a method of
        another object. A RuntimeError is raised if the port is not
        registered.

        Decorating the method with gr.msg_handler("in") registers the port
        and sets the handler in one place, without these calls in
        __init__(). The example does it by hand, once with PMTs and once
        with the names as str:

            >>> class collector(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "collector", None, None)
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle_msg)
            ...         self.messages = []
            ...     def handle_msg(self, msg):
            ...         self.messages.append(pmt.to_python(msg))
            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> rx = collector()
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", rx, "in")
            >>> tb.start()
            >>> tx.message_port_pub(pmt.intern("out"), pmt.to_pmt({"freq": 915e6}))
            >>> tx.message_port_pub(pmt.intern("out"), pmt.intern("done"))
            >>> while len(rx.messages) < 2:
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> rx.messages
            [{'freq': 915000000.0}, 'done']
            >>> rx.message_port_register_in("more")
            >>> rx.set_msg_handler("more", rx.handle_msg)
            >>> rx.set_msg_handler("other", rx.handle_msg)
            Traceback (most recent call last):
                ...
            RuntimeError: attempt to set_msg_handler_pybind() on invalid input message port!
        """
        if isinstance(which_port, str):
            which_port = pmt.intern(which_port)
        self.gateway.set_msg_handler_pybind(
            which_port, handler_function.__name__)
        # Save handler object in class so it's not garbage collected
        self.msg_handlers[which_port] = handler_function
        if self._block_error_sink is not None:
            self._guard_msg_handler(handler_function)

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

        It is not related to gr.pubsub, which has a publish() of its own:
        in a block that is also a gr.pubsub, this is what blk.publish is,
        and pubsub.publish(blk, key, function) is the other.

            >>> class beacon(gr.msg_block):
            ...     msg_outputs = ["out"]
            >>> blk = beacon()
            >>> blk.message_ports_out()
            #(out)
            >>> blk.publish("out", {"count": 3})        # nothing is connected: no one gets it
            >>> blk.publish("status", "ok")             # doctest: +NORMALIZE_WHITESPACE
            Traceback (most recent call last):
                ...
            RuntimeError: publish(): beacon has no output message port 'status';
            registered output message ports: 'out'. Declare it in msg_outputs of
            the class or call message_port_register_out()
            >>> blk.publish("out", None)
            Traceback (most recent call last):
                ...
            TypeError: publish(): None is not a message; use pmt.PMT_NIL for the null PMT

        gr.msg_handler has an example that sends and receives.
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
    A block without a fixed relation between the numbers of its input and
    output items. It is also the class for blocks that only have message
    ports. A subclass defines general_work(input_items, output_items), see
    gateway_block.general_work(), and may define forecast().

    Args:
    name (str): block name. Optional: if omitted or None, the name of
    the class of the instance, type(self).__name__, is used, so a
    subclass gets its own name. This is the plain class name and not
    __qualname__: a nested class does not get a dotted name. A name that
    is passed, including the empty string, is used as it is.

    in_sig (gr.py_io_signature): input port signature; None (the
    default) for no input ports

    out_sig (gr.py_io_signature): output port signature; None (the
    default) for no output ports

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature. Use gr.vector for a vector port.

    Define general_work(self, input_items, output_items). A class that
    defines work instead, a general_work or forecast that cannot be
    called by GNU Radio, and a block created without general_work are
    reported as a gr.BlockDefinitionWarning; to silence that, use
    warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    general_work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may be left out if general_work is decorated with
    gr.ports, which takes the ports from the signature of general_work:
    positional parameters are the inputs, keyword-only parameters the
    output buffers to fill. gr.ports on work is an error here.

    This block drops the items that are not positive. It tells with
    consume() how many input items it has used, and returns how many
    output items it has made:

        >>> class keep_positive(gr.basic_block):
        ...     def __init__(self):
        ...         gr.basic_block.__init__(self, "keep_positive", [numpy.float32], [numpy.float32])
        ...     def general_work(self, input_items, output_items):
        ...         n = min(len(input_items[0]), len(output_items[0]))
        ...         x = input_items[0][:n]
        ...         kept = x[x > 0]
        ...         output_items[0][:len(kept)] = kept
        ...         self.consume(0, n)
        ...         return len(kept)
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
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, -2, 3, -4, 5]), keep_positive(), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [1.0, 3.0, 5.0]

    See gateway_block.set_msg_handler() for a block with message ports.

    The stream tags of the block can be declared: in_tags are those it
    needs, out_tags those it adds, as a mapping of the name of a key to the
    type of its value or a list of gr.tag_key, for all inputs or outputs:

        gr.sync_block.__init__(self, "burst", [np.complex64], [np.complex64],
                               in_tags={'packet_len': int},
                               out_tags=[gr.tag_key('burst_start', bool)])

    or per port, {0: {'packet_len': int}, 1: [...]}, with nothing for the
    ports left out. A block that was given out_tags can add no other tags;
    one that was given in_tags reads these with values of their types, see
    tags(). gr.tag_info(block) gives what was declared, gr.check_tags()
    looks for tags that are needed and not emitted. See gr.declared_tags.
    """

    def __init__(self, name=None, in_sig=_UNSET, out_sig=_UNSET, *, in_tags=None, out_tags=None):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.basic_block):
            ...     def __init__(self, gain):
            ...         gr.basic_block.__init__(self, "my_block", [numpy.float32], [numpy.float32])
            ...         self.gain = gain
            ...     def general_work(self, input_items, output_items):
            ...         n = min(len(input_items[0]), len(output_items[0]))
            ...         output_items[0][:n] = self.gain * input_items[0][:n]
            ...         self.consume_each(n)
            ...         return n
            >>> my_block(2).name()
            'my_block'
        """
        name = _block_name(self, name)
        _reject_ports(type(self).work, "{} '{}'".format(type(self).__name__, name))
        in_sig, out_sig = _block_signatures(self, name, in_sig, out_sig, method='general_work')
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL,
                               in_tags=in_tags,
                               out_tags=out_tags
                               )

    def __init_subclass__(cls, **kwargs):
        # First what is an error, then the warnings of gateway_block: a
        # decorated work would also be reported as "defines work() but
        # no general_work()".
        _reject_ports(cls.work, cls.__qualname__)
        super().__init_subclass__(**kwargs)

    def consume_items(self, nitems):
        """
        Does nothing: general_work() of a basic_block consumes its input
        itself, with consume() or consume_each().

            >>> class demo(gr.basic_block):
            ...     def general_work(self, input_items, output_items):
            ...         return 0
            >>> demo("demo", [numpy.float32], [numpy.float32]).consume_items(4)
        """
        pass


class sync_block(gateway_block):
    """
    A block that makes one output item for each input item. Sources, which
    have no inputs, and sinks, which have no outputs, are sync blocks too.
    A subclass defines work(input_items, output_items), see
    gateway_block.work().

    Args:
    name (str): block name. Optional: if omitted or None, the name of
    the class of the instance, type(self).__name__, is used, so a
    subclass gets its own name. This is the plain class name and not
    __qualname__: a nested class does not get a dotted name. A name that
    is passed, including the empty string, is used as it is.

    in_sig (gr.py_io_signature): input port signature; None, or
    left out, for no input ports

    out_sig (gr.py_io_signature): output port signature; None, or
    left out, for no output ports

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature. Use gr.vector for a vector port.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may also be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work; if they
    are given then, they must agree with it.

    Example:
        class my_scaler(gr.sync_block):
            def __init__(self):
                super().__init__(in_sig=[numpy.float32], out_sig=[numpy.float32])

        my_scaler().name()  # 'my_scaler'

    or, with gr.ports:
        class my_scaler(gr.sync_block):
            def __init__(self):
                super().__init__()

            @gr.ports
            def work(self, x: numpy.float32) -> numpy.float32:
                return 2 * x

    Define work(self, input_items, output_items). A class that defines
    general_work instead, a work that cannot be called by GNU Radio,
    and a block created without work are reported as a
    gr.BlockDefinitionWarning; to silence that, use
    warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)

    A source, a block with an input and an output, and a sink. The source
    returns -1 when its data is used up, which ends the flowgraph.

        >>> class source(gr.sync_block):
        ...     def __init__(self, data):
        ...         gr.sync_block.__init__(self, "source", None, [numpy.float32])
        ...         self.data = list(data)
        ...     def work(self, input_items, output_items):
        ...         n = min(len(self.data), len(output_items[0]))
        ...         output_items[0][:n] = self.data[:n]
        ...         del self.data[:n]
        ...         return n or -1
        >>> class multiply_const(gr.sync_block):
        ...     def __init__(self, k):
        ...         gr.sync_block.__init__(self, "multiply_const", [numpy.float32], [numpy.float32])
        ...         self.k = k
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = self.k * input_items[0]
        ...         return len(output_items[0])
        >>> class sink(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
        ...         self.data = []
        ...     def work(self, input_items, output_items):
        ...         self.data.extend(input_items[0].tolist())
        ...         return len(input_items[0])
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, 2, 3]), multiply_const(2), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [2.0, 4.0, 6.0]

    A block with two inputs gets two input arrays of the same length:

        >>> class add(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "add", [numpy.float32, numpy.float32], [numpy.float32])
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = input_items[0] + input_items[1]
        ...         return len(output_items[0])
        >>> tb = gr.top_block()
        >>> a, b, blk, snk = source([1, 2, 3]), source([10, 20, 30]), add(), sink()
        >>> tb.connect(a, (blk, 0))
        >>> tb.connect(b, (blk, 1))
        >>> tb.connect(blk, snk)
        >>> tb.run()
        >>> snk.data
        [11.0, 22.0, 33.0]

    The stream tags of the block can be declared: in_tags are those it
    needs, out_tags those it adds, as a mapping of the name of a key to the
    type of its value or a list of gr.tag_key, for all inputs or outputs:

        gr.sync_block.__init__(self, "burst", [np.complex64], [np.complex64],
                               in_tags={'packet_len': int},
                               out_tags=[gr.tag_key('burst_start', bool)])

    or per port, {0: {'packet_len': int}, 1: [...]}, with nothing for the
    ports left out. A block that was given out_tags can add no other tags;
    one that was given in_tags reads these with values of their types, see
    tags(). gr.tag_info(block) gives what was declared, gr.check_tags()
    looks for tags that are needed and not emitted. See gr.declared_tags.
    """

    def __init__(self, name=None, in_sig=_UNSET, out_sig=_UNSET, *, in_tags=None, out_tags=None):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.sync_block):
            ...     def __init__(self, gain):
            ...         gr.sync_block.__init__(self, "my_block", [numpy.float32], [numpy.float32])
            ...         self.gain = gain
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = self.gain * input_items[0]
            ...         return len(output_items[0])
            >>> my_block(2).name()
            'my_block'
        """
        # Check the name first: a misplaced signature is the likelier mistake
        name = _block_name(self, name)
        in_sig, out_sig = _block_signatures(self, name, in_sig, out_sig)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_SYNC,
                               in_tags=in_tags,
                               out_tags=out_tags
                               )
        self._decim = 1
        self._interp = 1

    def consume_items(self, nitems):
        """
        Consume nitems items of every input. It is called with the value
        that work() has returned; a block does not call it itself.
        """
        if (nitems > 0):
            self.gateway.consume_each(nitems)


class decim_block(gateway_block):
    """
    A block that makes one output item for every decim input items. A
    subclass defines work(input_items, output_items), see
    gateway_block.work(); the input arrays are decim times as long as the
    output arrays.

    Args:
    name (str): block name. Optional: if omitted or None, the name of
    the class of the instance, type(self).__name__, is used, so a
    subclass gets its own name. This is the plain class name and not
    __qualname__: a nested class does not get a dotted name. A name that
    is passed, including the empty string, is used as it is.

    in_sig (gr.py_io_signature): input port signature; None, or
    left out, for no input ports

    out_sig (gr.py_io_signature): output port signature; None, or
    left out, for no output ports

    decim (int): decimation factor, the number of input items for one output
    item (required; it only has a default value because
    it follows the optional arguments)

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature. Use gr.vector for a vector port.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may also be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work; if they
    are given then, they must agree with it. decim is then passed by
    keyword: super().__init__(decim=4). With gr.ports(window=W, hop=H)
    on work, which hands work sliding windows of the input, decim is
    left out: it is the hop.

    This block adds up every two items of its input:

        >>> class sum_pairs(gr.decim_block):
        ...     def __init__(self):
        ...         gr.decim_block.__init__(self, "sum_pairs", [numpy.float32], [numpy.float32], 2)
        ...     def work(self, input_items, output_items):
        ...         n = len(output_items[0])
        ...         output_items[0][:] = input_items[0].reshape(n, 2).sum(axis=1)
        ...         return n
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
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, 2, 3, 4, 5, 6]), sum_pairs(), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [3.0, 7.0, 11.0]
        >>> blk.relative_rate()
        0.5

    The stream tags of the block can be declared: in_tags are those it
    needs, out_tags those it adds, as a mapping of the name of a key to the
    type of its value or a list of gr.tag_key, for all inputs or outputs:

        gr.sync_block.__init__(self, "burst", [np.complex64], [np.complex64],
                               in_tags={'packet_len': int},
                               out_tags=[gr.tag_key('burst_start', bool)])

    or per port, {0: {'packet_len': int}, 1: [...]}, with nothing for the
    ports left out. A block that was given out_tags can add no other tags;
    one that was given in_tags reads these with values of their types, see
    tags(). gr.tag_info(block) gives what was declared, gr.check_tags()
    looks for tags that are needed and not emitted. See gr.declared_tags.
    """

    def __init__(self, name=None, in_sig=_UNSET, out_sig=_UNSET, decim=None, *, in_tags=None, out_tags=None):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.decim_block):
            ...     def __init__(self, decim):
            ...         gr.decim_block.__init__(self, "my_block", [numpy.float32], [numpy.float32], decim)
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = input_items[0][::self._decim]
            ...         return len(output_items[0])
            >>> my_block(4).relative_rate()
            0.25
        """
        # Check the name first: a misplaced signature is the likelier mistake
        name = _block_name(self, name)
        hop = _window_decim(self, name, decim)
        if hop is not None:
            decim = hop
        if decim is None:
            raise TypeError(_missing_argument(decim_block, 'decim'))
        in_sig, out_sig = _block_signatures(self, name, in_sig, out_sig)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM,
                               in_tags=in_tags,
                               out_tags=out_tags
                               )
        self._decim = decim
        self._interp = 1
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)
        if hop is not None:
            _window_setup(self)

    def consume_items(self, nitems):
        """
        Consume nitems times decim items of every input. It is called with
        the value that work() has returned; a block does not call it itself.
        """
        if (nitems > 0):
            self.gateway.consume_each(int(nitems * self._decim))

    def forecast(self, noutput_items, ninputs):
        """
        Return the number of input items needed on each input for
        noutput_items output items: decim times as many, plus
        history() - 1.

            >>> class demo(gr.decim_block):
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = input_items[0][::4]
            ...         return len(output_items[0])
            >>> demo("demo", [numpy.float32], [numpy.float32], 4).forecast(8, 1)
            [32]
        """
        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]


class interp_block(gateway_block):
    """
    A block that makes interp output items for each input item. A subclass
    defines work(input_items, output_items), see gateway_block.work(); the
    output arrays are interp times as long as the input arrays.

    Args:
    name (str): block name. Optional: if omitted or None, the name of
    the class of the instance, type(self).__name__, is used, so a
    subclass gets its own name. This is the plain class name and not
    __qualname__: a nested class does not get a dotted name. A name that
    is passed, including the empty string, is used as it is.

    in_sig (gr.py_io_signature): input port signature; None, or
    left out, for no input ports

    out_sig (gr.py_io_signature): output port signature; None, or
    left out, for no output ports

    interp (int): interpolation factor, the number of output items for one
    input item (required; it only has a default value because
    it follows the optional arguments)

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature. Use gr.vector for a vector port.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may also be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work; if they
    are given then, they must agree with it. interp is then passed by
    keyword: super().__init__(interp=4).

    This block repeats each item of its input three times:

        >>> class repeat3(gr.interp_block):
        ...     def __init__(self):
        ...         gr.interp_block.__init__(self, "repeat3", [numpy.float32], [numpy.float32], 3)
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = numpy.repeat(input_items[0], 3)
        ...         return len(output_items[0])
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
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, 2]), repeat3(), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        >>> blk.relative_rate()
        3.0

    The stream tags of the block can be declared: in_tags are those it
    needs, out_tags those it adds, as a mapping of the name of a key to the
    type of its value or a list of gr.tag_key, for all inputs or outputs:

        gr.sync_block.__init__(self, "burst", [np.complex64], [np.complex64],
                               in_tags={'packet_len': int},
                               out_tags=[gr.tag_key('burst_start', bool)])

    or per port, {0: {'packet_len': int}, 1: [...]}, with nothing for the
    ports left out. A block that was given out_tags can add no other tags;
    one that was given in_tags reads these with values of their types, see
    tags(). gr.tag_info(block) gives what was declared, gr.check_tags()
    looks for tags that are needed and not emitted. See gr.declared_tags.
    """

    def __init__(self, name=None, in_sig=_UNSET, out_sig=_UNSET, interp=None, *, in_tags=None, out_tags=None):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.interp_block):
            ...     def __init__(self, interp):
            ...         gr.interp_block.__init__(self, "my_block", [numpy.float32], [numpy.float32], interp)
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = numpy.repeat(input_items[0], self._interp)
            ...         return len(output_items[0])
            >>> my_block(4).relative_rate()
            4.0
        """
        # Check the name first: a misplaced signature is the likelier mistake
        name = _block_name(self, name)
        if interp is None:
            raise TypeError(_missing_argument(interp_block, 'interp'))
        in_sig, out_sig = _block_signatures(self, name, in_sig, out_sig)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM,
                               in_tags=in_tags,
                               out_tags=out_tags
                               )
        self._decim = 1
        self._interp = interp
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)

    def consume_items(self, nitems):
        """
        Consume nitems divided by interp items of every input. It is called
        with the value that work() has returned; a block does not call it
        itself.
        """
        if (nitems > 0):
            self.gateway.consume_each(int(nitems / self._interp))

    def forecast(self, noutput_items, ninputs):
        """
        Return the number of input items needed on each input for
        noutput_items output items: noutput_items divided by interp, plus
        history() - 1.

            >>> class demo(gr.interp_block):
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = numpy.repeat(input_items[0], 4)
            ...         return len(output_items[0])
            >>> demo("demo", [numpy.float32], [numpy.float32], 4).forecast(8, 1)
            [2]
        """
        # print("{},{},{}".format(noutput_items, ninputs, [self.fixed_rate_noutput_to_ninput(noutput_items)  for ii in range(ninputs)]))

        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]


class msg_block(gateway_block):
    """
    Base class for Python blocks that only have message ports.

    Use it for a block that has no stream inputs or outputs and does all
    of its work in message handlers. For a block with stream ports, use
    gr.sync_block, gr.basic_block, gr.decim_block or gr.interp_block.

    Args:
    name (str): block name; defaults to the name of the class

    Example::

        class printer(gr.msg_block):
            def __init__(self):
                super().__init__()
                self.message_port_register_in(pmt.intern("in"))
                self.set_msg_handler(pmt.intern("in"), self.handle)

            def handle(self, msg):
                print(msg)

    The block behaves like a gr.basic_block with in_sig=None and
    out_sig=None. The scheduler never calls forecast or general_work on
    a block without stream ports, so there is no need to define work or
    general_work; if a derived class defines one, it is never called.

    A flowgraph of message-only blocks does not finish by itself: use
    start() and stop() on the top block instead of run().
    """

    def __init__(self, name=None):
        """
        Make the block; name defaults to the name of the class. A
        subclass calls it first in its own __init__() and then registers
        its message ports:

            >>> class collector(gr.msg_block):
            ...     def __init__(self):
            ...         super().__init__()
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle)
            ...         self.messages = []
            ...     def handle(self, msg):
            ...         self.messages.append(pmt.to_python(msg))
            >>> blk = collector()
            >>> blk.name()
            'collector'
            >>> blk.input_signature().max_streams(), blk.output_signature().max_streams()
            (0, 0)
            >>> blk.handle(pmt.to_pmt("hello"))     # what the flowgraph does for a message
            >>> blk.messages
            ['hello']
        """
        if name is None:
            name = type(self).__name__
        if not isinstance(name, str):
            raise TypeError("msg_block: name must be a str, not {}".format(type(name).__name__))
        gateway_block.__init__(self,
                               name=name,
                               in_sig=None,
                               out_sig=None,
                               block_type=gr.GW_BLOCK_GENERAL
                               )


########################################################################
# Tagged stream (packet) blocks
########################################################################
class _tagged_stream_block_meta(type):
    """
    Keeps isinstance() and issubclass() against gr.tagged_stream_block
    true for C++ tagged stream blocks. Before the Python base class took
    that name, it referred to the bound C++ gr::tagged_stream_block (still
    available as gr.gr_python.tagged_stream_block).
    """

    def __instancecheck__(cls, instance):
        if cls is tagged_stream_block and isinstance(instance, gr.tagged_stream_block):
            return True
        return type.__instancecheck__(cls, instance)

    def __subclasscheck__(cls, subclass):
        if cls is tagged_stream_block and isinstance(subclass, type) and \
                issubclass(subclass, gr.tagged_stream_block):
            return True
        return type.__subclasscheck__(cls, subclass)


class tagged_stream_block(gateway_block, metaclass=_tagged_stream_block_meta):
    """
    Block that works on packets carried as tagged streams: the Python
    counterpart of the C++ gr::tagged_stream_block, with the same contract.

    A tagged stream is an ordinary stream in which the first item of every
    packet carries a tag, with the key length_tag_key, whose value is the
    number of items in the packet. Override work(); it is called once per
    packet:

        class add_crc(gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(
                    self, "add_crc", in_sig=[np.uint8], out_sig=[np.uint8],
                    length_tag_key="packet_len")

            def calculate_output_stream_length(self, ninput_items):
                return ninput_items[0] + 4

            def work(self, input_items, output_items):
                packet = input_items[0]
                out = output_items[0]
                out[:len(packet)] = packet
                out[len(packet):len(packet) + 4] = crc(packet)
                return len(packet) + 4

    Args:
    name (str): block name. Optional: if omitted or None, the name of
    the class of the instance, type(self).__name__, is used.

    in_sig (gr.py_io_signature): input port signature; None for no
    input ports

    out_sig (gr.py_io_signature): output port signature; None for no
    output ports

    length_tag_key (str or PMT symbol): key of the length tags, on the
    inputs and on the outputs (required; it only has a default value
    because it follows the optional arguments). With an empty key the
    block does no packet handling at all, as in C++: work() gets
    whatever is available and must call consume() itself.

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature. Use gr.vector for a vector port.

    A signature may also be a mapping from port names to types, such as
    in_sig={"packet": numpy.uint8}; work then receives lists that also
    find a packet by the name of its port (input_items.packet), and
    connect accepts the name in place of the port number.

    in_sig and out_sig may also be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work; if they
    are given then, they must agree with it. The length tag key is then
    passed by keyword: super().__init__(length_tag_key="packet_len"). A
    decorated work that returns its items returns the output packet:

        @gr.ports
        def work(self, packet: np.uint8) -> np.uint8:
            return packet[::-1]

    As for the other Python blocks, a class that defines general_work
    instead of work, a work that cannot be called by GNU Radio, and a
    block created without work are reported as a
    gr.BlockDefinitionWarning, and an exception raised in work(), or by
    the packet handling of this class, reaches the caller of run() or
    wait() of a gr.top_block(raise_block_errors=True).

    work(input_items, output_items):
    input_items[i] is exactly one whole packet of input i. output_items[o]
    is all the space there is, at least calculate_output_stream_length()
    items. Return the number of items written to every output: that is
    the length of the output packet. The base class then consumes the
    input packets and puts the length tag on the first item of the packet
    on every output. Returning 0 consumes the input packets and emits no
    packet. Returning gr.WORK_DONE (-1) ends the block.

    calculate_output_stream_length(ninput_items):
    The base class does not call work() before the output has room for
    this many items. The default is the longest input packet times
    relative_rate(). Override it when the output packet can be longer
    than that. A block without inputs (a packet source) has to override
    it and return the length of the packet it will emit next (0 for
    "nothing to send now").

    Inputs: work() is only called when every input holds a whole packet.
    The length tag is looked for on the first item of each input; if
    there is none, RuntimeError is raised. One packet is taken from every
    input per call.

    Tags: the block uses the tag propagation policy gr.TPP_TSB. The
    length tags of the inputs are not propagated and get_tags_in_range()
    and get_tags_in_window() of this class leave them out. Other tags on
    the first item of an input packet are copied to the first item of
    the output packet on every output. Tags anywhere else in a packet are
    not propagated. To do it yourself, call
    set_tag_propagation_policy(gr.TPP_DONT) and use get_tags_in_window()
    and add_item_tag() in work().

    In work(), self.tags(port) gives the tags of the input packet, also
    without the length tags, each with the index of its item in the
    packet, and self.add_tag(port, index, key, value) puts a tag on item
    index of the output packet.

    Packet size: a packet has to fit into the buffers. An input packet
    can be at most one item shorter than the buffer of the block upstream
    and an output packet at most half of this block's output buffer. The
    default buffers hold 64 KiB. For larger packets call
    set_min_output_buffer(), on the upstream block for the input and on
    this block for the output, before the flowgraph starts.

    Declared tags: with in_tags or out_tags, see gr.declared_tags, the
    length tag is declared as well, an int that the block needs at every
    input and puts on every output, so that gr.check_tags() finds it. The
    block itself writes the length tags, whatever out_tags says.

    Empty packets (a length tag of 0) behave as in C++: the block waits
    for one item on every input before it looks at the tags, and the last
    length tag on that item counts. An empty packet followed by another
    packet is therefore skipped on input 0, and work() is not called for
    it.

    The stream tags of the block can be declared: in_tags are those it
    needs, out_tags those it adds, as a mapping of the name of a key to the
    type of its value or a list of gr.tag_key, for all inputs or outputs:

        gr.sync_block.__init__(self, "burst", [np.complex64], [np.complex64],
                               in_tags={'packet_len': int},
                               out_tags=[gr.tag_key('burst_start', bool)])

    or per port, {0: {'packet_len': int}, 1: [...]}, with nothing for the
    ports left out. A block that was given out_tags can add no other tags;
    one that was given in_tags reads these with values of their types, see
    tags(). gr.tag_info(block) gives what was declared, gr.check_tags()
    looks for tags that are needed and not emitted. See gr.declared_tags.
    """

    def __init__(self, name=None, in_sig=_UNSET, out_sig=_UNSET, length_tag_key=_UNSET, *, in_tags=None, out_tags=None):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__(). This block puts
        a zero after every packet; gr_unittest.run_block() runs it on two
        packets, of two items and of one:

            >>> from gnuradio import gr_unittest
            >>> class add_zero(gr.tagged_stream_block):
            ...     def __init__(self):
            ...         gr.tagged_stream_block.__init__(self, "add_zero", [numpy.uint8], [numpy.uint8],
            ...                                         length_tag_key="packet_len")
            ...     def calculate_output_stream_length(self, ninput_items):
            ...         return ninput_items[0] + 1
            ...     def work(self, input_items, output_items):
            ...         packet = input_items[0]
            ...         output_items[0][:len(packet)] = packet
            ...         output_items[0][len(packet)] = 0
            ...         return len(packet) + 1
            >>> result = gr_unittest.run_block(add_zero(), numpy.array([1, 2, 3], dtype=numpy.uint8),
            ...                                in_tags=[(0, "packet_len", 2), (2, "packet_len", 1)], tags=True)
            >>> result.data.tolist()
            [1, 2, 0, 3, 0]
            >>> [(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value)) for tag in result.tags]
            [(0, 'packet_len', 3), (3, 'packet_len', 2)]
        """
        # Check the name first: a misplaced signature is the likelier mistake
        name = _block_name(self, name)
        if length_tag_key is _UNSET:
            raise TypeError(_missing_argument(tagged_stream_block, 'length_tag_key'))
        if isinstance(length_tag_key, str):
            key_str = length_tag_key
        elif isinstance(length_tag_key, pmt.pmt_base) and pmt.is_symbol(length_tag_key):
            key_str = pmt.symbol_to_string(length_tag_key)
        else:
            raise TypeError(
                "{}: length_tag_key must be a str or a PMT symbol, not {}".format(
                    name, type(length_tag_key).__name__))
        in_sig, out_sig = _block_signatures(self, name, in_sig, out_sig)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL,
                               in_tags=in_tags,
                               out_tags=out_tags
                               )
        self._length_tag_key_str = key_str
        self._length_tag_key = pmt.intern(key_str)
        if key_str and (self._in_tags is not None or self._out_tags is not None):
            # what every tagged stream block needs and emits
            _declared_tags._declare_length_tag(self, key_str)
        # Length of the next packet on every input; 0: not known yet.
        self._n_input_items_reqd = []
        # Tags (without the length tags) on the first item of that packet.
        self._first_item_tags = []
        self._min_noutput_items_raised = False
        self.gateway.set_tag_propagation_policy(gr.TPP_TSB)

    @property
    def length_tag_key(self):
        """The key of the length tags, as a str."""
        return self._length_tag_key_str

    ####################################################################
    # To override
    ####################################################################
    def work(self, input_items, output_items):
        """
        Process one packet per input; return the length of the output
        packet. To be overridden in a derived class.
        """
        raise NotImplementedError(
            "{}: work not implemented; every tagged_stream_block must define "
            "work(self, input_items, output_items){}".format(
                _describe(self),
                " (it defines general_work(), which only a basic_block uses)"
                if type(self).general_work is not gateway_block.general_work else ""))

    def calculate_output_stream_length(self, ninput_items):
        """
        Return the most items work() will produce for input packets of
        the lengths ninput_items (one int per input).
        """
        if not ninput_items:
            raise NotImplementedError(
                "{}: a tagged stream block without inputs must override "
                "calculate_output_stream_length() to return the length of its "
                "next packet".format(self.gateway.name()))
        return int(math.floor(self.gateway.relative_rate() * max(ninput_items) + 0.5))

    def parse_length_tags(self, tags):
        """
        Return the length of the packet on every input, as a list with
        one int per input, or None where there is no length tag.

        tags holds, for every input, the list of tags on the first item
        of the packet. Override this only if the length is not stored in
        one tag with the length tag key.
        """
        key = self._length_tag_key
        lengths = [None] * len(tags)
        for i, port_tags in enumerate(tags):
            for tag in port_tags:
                if pmt.eq(tag.key, key):
                    if not pmt.is_integer(tag.value):
                        raise ValueError(
                            "{}: the value of the length tag '{}' on input {} at item {} "
                            "is not an integer: {}".format(
                                self.gateway.name(), self._length_tag_key_str, i,
                                tag.offset, tag.value))
                    lengths[i] = pmt.to_long(tag.value)
        return lengths

    def update_length_tags(self, n_produced, n_ports):
        """
        Put the length tag of a packet of n_produced items on the next
        item of each of the n_ports outputs. Override this only if the
        length is not to be stored in one tag with the length tag key.
        """
        value = pmt.from_long(n_produced)
        for i in range(n_ports):
            self.gateway.add_item_tag(i, self.gateway.nitems_written(i),
                                      self._length_tag_key, value, pmt.PMT_F)

    ####################################################################
    # Tags without the length tags
    ####################################################################
    def _without_length_tags(self, tags):
        key = self._length_tag_key
        return [tag for tag in tags if not pmt.eq(tag.key, key)]

    def get_tags_in_range(self, which_input, abs_start, abs_end, key=None):
        """
        The tags of an input with offsets in [abs_start, abs_end), without
        the length tags. With key, only the tags with that key.
        """
        if key is None:
            tags = self.gateway.get_tags_in_range(which_input, abs_start, abs_end)
        else:
            tags = self.gateway.get_tags_in_range(which_input, abs_start, abs_end, key)
        return self._without_length_tags(tags)

    def get_tags_in_window(self, which_input, rel_start, rel_end, key=None):
        """
        The tags of an input in [rel_start, rel_end), counted from the
        first item of the packet given to work(), without the length
        tags. With key, only the tags with that key.
        """
        if key is None:
            tags = self.gateway.get_tags_in_window(which_input, rel_start, rel_end)
        else:
            tags = self.gateway.get_tags_in_window(which_input, rel_start, rel_end, key)
        return self._without_length_tags(tags)

    def tags(self, port=0, key=None, mismatch='raise'):
        """
        The stream tags on the packet that work() was called with on
        input port, without the length tags: a list of gr.WorkTag, sorted
        by offset. See gateway_block.tags(); index counts from the first
        item of the packet, so input_items[port][tag.index] is the tagged
        item.

            def work(self, input_items, output_items):
                for tag in self.tags(0):
                    tag.index, tag.key, tag.value

        key may be a gr.tag_key and mismatch says what to do about a
        value of another type, as in gateway_block.tags().
        """
        length_key = self._length_tag_key
        return [tag for tag in gateway_block.tags(self, port, key, mismatch)
                if not pmt.eq(tag.pmt_key, length_key)]

    ####################################################################
    # Not to override
    ####################################################################
    def forecast(self, noutput_items, ninputs):
        """
        Ask the scheduler for the whole next packet on every input, or
        for at least one item while its length is not known.
        """
        reqd = self._n_input_items_reqd
        unknown = max(1, int(math.floor(noutput_items / self.gateway.relative_rate() + 0.5)))
        return [reqd[i] if i < len(reqd) and reqd[i] else unknown for i in range(ninputs)]

    def _missing_length_tag(self, which_input, navailable):
        gw = self.gateway
        start = gw.nitems_read(which_input)
        found = gw.get_tags_in_range(which_input, start, start + navailable, self._length_tag_key)
        if found:
            where = "the next one is at item {}".format(min(tag.offset for tag in found))
        else:
            where = "there is none in the {} items available".format(navailable)
        return RuntimeError(
            "{}: missing length tag '{}' on input {}: a packet has to start at item {}, "
            "but that item has no length tag; {}".format(
                gw.name(), self._length_tag_key_str, which_input, start, where))

    def handle_general_work(self, noutput_items,
                            ninput_items,
                            input_items,
                            output_items):
        """
        This is the handler function for general_work calls from
        block_gateway in c++: it does the packet handling and calls work.
        """
        if self._block_error_sink is None:
            return self._packet_work(noutput_items, ninput_items, input_items, output_items)

        # The top block was made with raise_block_errors=True: an exception
        # of work(), or of the packet handling, goes to that top block.
        if self._block_error_failed:
            # forecast, start or a message handler failed before
            return -1
        try:
            return self._packet_work(noutput_items, ninput_items, input_items, output_items)
        except Exception as exc:
            if not self._hand_over_block_error(exc, "work"):
                raise
            return -1

    def _named_packet_items(self, ii, oo):
        """Give the lists for work() the port names of a mapping signature."""
        named = self._gr_named_items
        if named is not None:
            if named[0] is not None:
                ii = named[0](ii)
            if named[1] is not None:
                oo = named[1](oo)
        return ii, oo

    def _work_on(self, ii, oo):
        """Call work(); tags() and add_tag() count from the first item of the packet."""
        self._work_items = (ii, oo)
        try:
            return self.work(ii, oo)
        finally:
            self._work_items = None

    def _packet_work(self, noutput_items, ninput_items, input_items, output_items):
        gw = self.gateway
        ninputs = len(input_items)
        noutputs = len(output_items)
        in_types = self.in_sig().port_types(ninputs)
        out_types = self.out_sig().port_types(noutputs)

        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.restype = ctypes.c_void_p
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

        if not self._length_tag_key_str:
            # No length tag key: an ordinary general block, as in C++.
            ii = [pointer_to_ndarray(get_pointer(input_items[i], None), in_types[i], ninput_items[i])
                  for i in range(ninputs)]
            oo = [pointer_to_ndarray(get_pointer(output_items[i], None), out_types[i], noutput_items)
                  for i in range(noutputs)]
            ii, oo = self._named_packet_items(ii, oo)
            r = self._work_on(ii, oo)
            if type(r) is not int:
                _check_work_result(self, "work", r)
            return r

        # Read the length tags, unless there are no inputs or the lengths
        # are known from an earlier call that had to wait.
        reqd = self._n_input_items_reqd
        if ninputs and (len(reqd) != ninputs or reqd[0] == 0):
            tags = []
            for i in range(ninputs):
                start = gw.nitems_read(i)
                tags.append(gw.get_tags_in_range(i, start, start + 1))
            reqd = list(self.parse_length_tags(tags))
            if len(reqd) != ninputs:
                raise ValueError(
                    "{}: parse_length_tags() returned {} lengths for {} inputs".format(
                        gw.name(), len(reqd), ninputs))
            for i in range(ninputs):
                if reqd[i] is None:
                    raise self._missing_length_tag(i, ninput_items[i])
                reqd[i] = int(reqd[i])
                if reqd[i] < 0:
                    raise ValueError(
                        "{}: negative packet length {} in the length tag '{}' on input {} "
                        "at item {}".format(gw.name(), reqd[i], self._length_tag_key_str, i,
                                            gw.nitems_read(i)))
            self._n_input_items_reqd = reqd
            self._first_item_tags = [self._without_length_tags(port_tags) for port_tags in tags]

        for i in range(ninputs):
            if reqd[i] > ninput_items[i]:
                return 0

        if noutputs:
            min_output_size = int(self.calculate_output_stream_length(list(reqd)))
            if noutput_items < min_output_size:
                if not gw.is_set_max_noutput_items() and min_output_size > gw.max_noutput_items() // 2:
                    raise RuntimeError(
                        "{}: a packet of {} output items does not fit: the output buffer "
                        "holds {} items and a packet can take up half of it. Call "
                        "set_min_output_buffer({}) on this block before the flowgraph "
                        "starts.".format(gw.name(), min_output_size, gw.max_noutput_items(),
                                         2 * min_output_size))
                gw.set_min_noutput_items(min_output_size)
                self._min_noutput_items_raised = True
                return 0
            if self._min_noutput_items_raised:
                gw.set_min_noutput_items(1)
                self._min_noutput_items_raised = False

        ii = [pointer_to_ndarray(get_pointer(input_items[i], None), in_types[i], reqd[i])
              for i in range(ninputs)]
        oo = [pointer_to_ndarray(get_pointer(output_items[i], None), out_types[i], noutput_items)
              for i in range(noutputs)]
        ii, oo = self._named_packet_items(ii, oo)

        n_produced = self._work_on(ii, oo)

        if n_produced is None:
            raise TypeError(
                "{}: work() must return the number of items in the output packet, "
                "not None".format(gw.name()))
        if type(n_produced) is not int:
            if not _int_castable(n_produced):
                raise _block_return_error(
                    "{}: work() returned {}; it must return the number of items in the output "
                    "packet as an int".format(_describe(self), _short_repr(n_produced)))
            n_produced = int(n_produced)
        if n_produced == int(gr.WORK_DONE):
            return n_produced
        if noutputs and n_produced > noutput_items:
            raise RuntimeError(
                "{}: work() returned {} items but the output had room for {}; "
                "calculate_output_stream_length() has to return at least what work() "
                "produces".format(gw.name(), n_produced, noutput_items))

        for i in range(ninputs):
            gw.consume(i, reqd[i])

        if n_produced > 0:
            self.update_length_tags(n_produced, noutputs)
            if gw.tag_propagation_policy() == gr.TPP_TSB:
                for port_tags in self._first_item_tags:
                    for tag in port_tags:
                        for o in range(noutputs):
                            gw.add_item_tag(o, gw.nitems_written(o), tag.key, tag.value, tag.srcid)

        self._n_input_items_reqd = [0] * ninputs
        self._first_item_tags = []

        return n_produced
