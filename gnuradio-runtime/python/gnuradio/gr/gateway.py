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
import math

import pmt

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
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    length_tag_key (str or PMT symbol): key of the length tags, on the
    inputs and on the outputs. With an empty key the block does no packet
    handling at all, as in C++: work() gets whatever is available and
    must call consume() itself.

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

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

    Packet size: a packet has to fit into the buffers. An input packet
    can be at most one item shorter than the buffer of the block upstream
    and an output packet at most half of this block's output buffer. The
    default buffers hold 64 KiB. For larger packets call
    set_min_output_buffer(), on the upstream block for the input and on
    this block for the output, before the flowgraph starts.

    Empty packets (a length tag of 0) behave as in C++: the block waits
    for one item on every input before it looks at the tags, and the last
    length tag on that item counts. An empty packet followed by another
    packet is therefore skipped on input 0, and work() is not called for
    it.
    """

    def __init__(self, name, in_sig, out_sig, length_tag_key):
        if isinstance(length_tag_key, str):
            key_str = length_tag_key
        elif isinstance(length_tag_key, pmt.pmt_base) and pmt.is_symbol(length_tag_key):
            key_str = pmt.symbol_to_string(length_tag_key)
        else:
            raise TypeError(
                "{}: length_tag_key must be a str or a PMT symbol, not {}".format(
                    name, type(length_tag_key).__name__))
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL
                               )
        self._length_tag_key_str = key_str
        self._length_tag_key = pmt.intern(key_str)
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
        raise NotImplementedError("work not implemented")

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
            return self.work(ii, oo)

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

        n_produced = self.work(ii, oo)

        if n_produced is None:
            raise TypeError(
                "{}: work() must return the number of items in the output packet, "
                "not None".format(gw.name()))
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
