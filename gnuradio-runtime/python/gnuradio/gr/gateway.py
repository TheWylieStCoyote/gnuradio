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
import typing as _typing
from operator import index as _index

import pmt

from . import gr_python as gr
from . import tag_utils as _tag_utils
from . import _tag_types
from .tag_keys import tag_key as _tag_key
from . import declared_tags as _declared_tags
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


_T = _typing.TypeVar('_T')


def _tag_offset(tag):
    return tag.offset


########################################################################
# The guts that make this into a gr block
########################################################################


class gateway_block(object):

    # The arrays of input and of output items that work() is running on, for
    # tags() and add_tag(); None when work() is not running.
    _work_items = None

    # What the block declared with in_tags and out_tags; None if it did not.
    _in_tags = None
    _out_tags = None

    def __init__(self, name, in_sig, out_sig, block_type, in_tags=None, out_tags=None):
        if in_tags is not None or out_tags is not None:
            _declared_tags._declare_block(self, in_tags, out_tags)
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

        self._work_items = (ii, oo)
        try:
            if self._block_type != gr.GW_BLOCK_GENERAL:
                r = self.work(ii, oo)
                self.consume_items(r)
            else:
                r = self.general_work(ii, oo)
        finally:
            self._work_items = None

        return r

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

    def __init__(self, name, in_sig, out_sig, *, in_tags=None, out_tags=None):
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL,
                               in_tags=in_tags,
                               out_tags=out_tags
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

    def __init__(self, name, in_sig, out_sig, *, in_tags=None, out_tags=None):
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

    def __init__(self, name, in_sig, out_sig, decim, *, in_tags=None, out_tags=None):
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

    def __init__(self, name, in_sig, out_sig, interp, *, in_tags=None, out_tags=None):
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
        if (nitems > 0):
            self.gateway.consume_each(int(nitems / self._interp))

    def forecast(self, noutput_items, ninputs):
        # print("{},{},{}".format(noutput_items, ninputs, [self.fixed_rate_noutput_to_ninput(noutput_items)  for ii in range(ninputs)]))

        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]
