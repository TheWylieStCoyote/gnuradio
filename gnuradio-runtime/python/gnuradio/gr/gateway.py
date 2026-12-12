#
# Copyright 2011-2012, 2018, 2020 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import collections
import ctypes
import functools
import inspect
import sys

import numpy

from . import gr_python as gr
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
    """
    __slots__ = ('_fn', '_spec', '_per_item')

    def __init__(self, fn, spec=None, per_item=False):
        self._fn = fn
        self._spec = spec
        self._per_item = per_item
        if per_item and spec is not None:
            _check_per_item(fn, spec)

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
            self._spec = spec
        return self._spec

    in_names = property(lambda self: self._resolve().in_names)
    in_types = property(lambda self: self._resolve().in_types)
    out_types = property(lambda self: self._resolve().out_types)
    size_param = property(lambda self: self._resolve().size_param)
    out_names = property(lambda self: self._resolve().out_names)
    in_place = property(lambda self: self._resolve().in_place)
    per_item = property(lambda self: self._per_item)

    def __repr__(self):
        if self._spec is None:
            return '<gr.ports of {}: annotations not evaluated yet>'.format(self._fn.__qualname__)
        if self.out_names:
            outputs = ', '.join('{}: {}'.format(n, t) for n, t in zip(self.out_names, self.out_types))
        else:
            outputs = ', '.join(str(t) for t in self.out_types)
        return '<gr.ports of {}: in ({}) out ({}){}>'.format(
            self._fn.__qualname__,
            ', '.join('{}: {}'.format(n, t) for n, t in zip(self.in_names, self.in_types)),
            outputs, ' in place' if self.in_place else ' per item' if self._per_item else '')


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
                             "items have shape {} ({})".format(
                                 _block_desc(blk), port, res.shape[1:], out.shape[1:], spec.out_types[port]))
        if res.dtype != out.dtype and not numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
            raise TypeError("{}: output port {}: work() returned {} items, which cannot be stored in "
                            "a {} port without losing information; convert explicitly".format(
                                _block_desc(blk), port, res.dtype, out.dtype))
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
                             "call, but {} ({})".format(
                                 _block_desc(blk), port, res.shape, index, want, spec.out_types[port]))
        if res.dtype != out.dtype and not numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
            raise TypeError("{}: output port {}: work() returned a {} value for item {} of this call, "
                            "which cannot be stored in a {} port without losing information; convert "
                            "explicitly".format(_block_desc(blk), port, res.dtype, index, out.dtype))
        out[index] = res
    return False


def _per_item_work(fn, info):
    """The classic (input_items, output_items) method that calls fn once per item."""
    ndarray = numpy.ndarray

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
        if self.history() != 1:
            raise ValueError("{}: gr.ports(per_item=True) does not support a block with history ({}); "
                             "{}".format(_block_desc(self), self.history(), _PER_ITEM_BATCHED))
        interp, decim = self._interp, self._decim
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


def _ports_work(fn, per_item=False):
    if not inspect.isfunction(fn):
        raise TypeError("gr.ports must decorate the work method of a block, not {!r}".format(fn))
    if type(per_item) is not bool:
        raise TypeError("gr.ports: per_item must be True or False, not {!r}".format(per_item))
    spec = None
    positional, keyword_only = _port_parameters(fn, inspect.signature(fn))
    try:
        spec = _parse_ports(fn)
    except NameError:
        # A string annotation names something that is not defined yet:
        # try again when the first block is made.
        pass
    info = _ports_info(fn, spec, per_item)
    if per_item:
        if spec is None and (keyword_only or fn.__name__ == 'general_work'):
            # Known without the annotations: no need to wait for them.
            _check_per_item(fn, _ports_spec((), (), (), False, None, tuple(p.name for p in keyword_only),
                                            True, fn.__name__ == 'general_work'))
        return _per_item_work(fn, info)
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
    The parameter name is recorded as the name of the port. In a string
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
    annotation is the item type and the name is recorded as the name of
    the port. The parameter receives the numpy view of the output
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

    Not supported: other arguments to the decorator (reserved).
    Message ports are declared as before.

    Cost: the returning form makes one copy per output port and call;
    the in-place form makes none and costs about as much as the
    classic work(self, input_items, output_items), which remains, and
    every decorated work can still be called that way.

    in_sig and out_sig may then be left out of __init__; if given, they
    must agree with the annotations. What was found is available as
    ``type(blk).work.__gr_ports__`` (provisional).
    gr.basic_block takes its signatures from general_work in the same way.
    """
    per_item = kwargs.pop('per_item', False)
    if kwargs:
        raise TypeError("gr.ports: arguments ({}) are not supported yet; use a bare @gr.ports".format(
            ', '.join(sorted(kwargs))))
    if not args:
        if type(per_item) is not bool:
            raise TypeError("gr.ports: per_item must be True or False, not {!r}".format(per_item))
        return functools.partial(_ports_work, per_item=per_item) if per_item else _ports_work
    if len(args) != 1:
        raise TypeError("gr.ports: arguments are not supported yet; use a bare @gr.ports")
    return _ports_work(args[0], per_item)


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


def _same_signature(sig, types):
    if type(sig) is py_io_signature:
        gr_sig = sig.gr_io_signature()
        return (gr_sig.min_streams() == gr_sig.max_streams() == len(types) and
                tuple(sig.port_types(len(types))) == types)
    return tuple(numpy.dtype(t) for t in (sig or ())) == types


def _block_signatures(blk, blk_class, name, in_sig, out_sig, method='work', **required):
    """
    Give the io signatures to make blk with: those passed to __init__,
    or those of a work method (general_work in a basic_block) decorated
    with gr.ports.
    """
    info = getattr(getattr(type(blk), method), '__gr_ports__', None)
    if method == 'work':
        if getattr(type(blk).general_work, '__gr_ports__', None) is not None:
            raise TypeError("{} '{}': gr.ports is on general_work, which only a gr.basic_block calls; a "
                            "gr.{} calls work".format(type(blk).__name__, name, blk_class))
    elif info is not None and not info._fn.__name__ == 'general_work':
        raise TypeError("{} '{}': the general_work decorated with gr.ports must be a function named "
                        "general_work, not {}()".format(type(blk).__name__, name, info._fn.__qualname__))
    if info is None:
        missing = [n for n, v in (('in_sig', in_sig), ('out_sig', out_sig)) if v is _UNSET]
    else:
        missing = []
    missing += [n for n, v in required.items() if v is _UNSET]
    if missing:
        raise _missing_arguments(blk_class, missing)
    if info is None:
        return in_sig, out_sig

    spec = info._spec or info._resolve()
    for which, given, types in (('in_sig', in_sig, spec.in_types), ('out_sig', out_sig, spec.out_types)):
        if given is not _UNSET and not _same_signature(given, types):
            raise ValueError("{} '{}': {}={!r} differs from the ports that gr.ports found on {}(): [{}]. "
                             "Leave {} out, or make them agree".format(
                                 type(blk).__name__, name, which, given, info._fn.__qualname__,
                                 ', '.join(str(t) for t in types), which))
    return list(spec.in_types), list(spec.out_types)


def _reject_ports(work, what):
    if getattr(work, '__gr_ports__', None) is not None:
        raise TypeError("{}: gr.ports is on work, but a gr.basic_block calls general_work. Decorate "
                        "general_work (outputs as keyword-only parameters; it must report what it "
                        "consumed on each input), or use gr.sync_block, gr.decim_block or "
                        "gr.interp_block".format(what))


########################################################################
# The guts that make this into a gr block
########################################################################


class gateway_block(object):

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
        self.gateway.set_msg_handler_pybind(
            which_port, handler_function.__name__)
        # Save handler object in class so it's not garbage collected
        self.msg_handlers[which_port] = handler_function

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

    in_sig and out_sig may be left out if general_work is decorated with
    gr.ports, which takes the ports from the signature of general_work:
    positional parameters are the inputs, keyword-only parameters the
    output buffers to fill. gr.ports on work is an error here.
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET):
        _reject_ports(type(self).work, "{} '{}'".format(type(self).__name__, name))
        in_sig, out_sig = _block_signatures(self, 'basic_block', name, in_sig, out_sig, method='general_work')
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL
                               )

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _reject_ports(cls.work, cls.__qualname__)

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

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'sync_block', name, in_sig, out_sig)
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

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    decim is then passed by keyword: decim_block.__init__(self, name, decim=4).
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET, decim=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'decim_block', name, in_sig, out_sig, decim=decim)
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

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    interp is then passed by keyword: interp_block.__init__(self, name, interp=4).
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET, interp=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'interp_block', name, in_sig, out_sig, interp=interp)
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
