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

A block is a subclass of one of four classes, which are available as
gr.sync_block, gr.decim_block, gr.interp_block and gr.basic_block:

sync_block: as many output items as input items; also sources and sinks.

decim_block: one output item for every decim input items.

interp_block: interp output items for every input item.

basic_block: no fixed relation between input and output items; also blocks
that only have message ports.

The docstring of each has a complete example. See gateway_block, their
common base class, for what a block can override and call. The examples
assume

    >>> import numpy
    >>> from gnuradio import gr
"""

import numpy
import ctypes

from . import gr_python as gr
from .gr_python import io_signature  # , io_signaturev
from .gr_python import block_gateway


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
# io_signature for Python
########################################################################


class py_io_signature(object):
    """
    Describes the type/number of ports for block input or output.

    The blocks written in Python take one as in_sig and as out_sig. A
    plain list of numpy types, one per port, is enough for a block with a
    fixed number of ports; a py_io_signature is needed for a block that
    lets the flowgraph decide how many of its ports are connected:

        >>> sig = gr.py_io_signature(1, -1, [numpy.float32])
        >>> blk = gr.sync_block("add", sig, [numpy.float32])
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
        and, for ports with vectors as items, (type, length) tuples.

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

########################################################################
# The guts that make this into a gr block
########################################################################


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
    """

    def __init__(self, name, in_sig, out_sig, block_type):
        """
        Args:

        name (str): block name

        in_sig (gr.py_io_signature): input port signature

        out_sig (gr.py_io_signature): output port signature

        block_type: gr.GW_BLOCK_GENERAL, gr.GW_BLOCK_SYNC,
        gr.GW_BLOCK_DECIM or gr.GW_BLOCK_INTERP; the subclasses pass it.

        A signature can also be a sequence of numpy types, one for each
        port, or None or an empty sequence for no ports. A subclass must
        call the __init__ of its base class before it uses any other
        method of the block.

            >>> blk = gr.sync_block("demo", [numpy.float32, numpy.float32], None)
            >>> list(blk.in_sig())
            [dtype('float32'), dtype('float32')]
            >>> list(blk.out_sig())
            []
        """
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

        Python calls this for an attribute that the block object and its
        classes do not have. The attribute is then taken from the C++
        block, self.gateway, so that the methods of the C++ block can be
        called on the Python block. What the Python class defines comes
        first: work(), start(), stop(), forecast() and set_msg_handler()
        are the Python methods.

            >>> blk = gr.sync_block("demo", [numpy.float32], [numpy.float32])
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

    def to_basic_block(self):
        """
        Makes this block connectable by hier/top block python

        Returns the C++ block. connect() and msg_connect() call it for
        their arguments, so a Python block is passed to them as it is.

            >>> blk = gr.sync_block("demo", [numpy.float32], [numpy.float32])
            >>> blk.to_basic_block() is blk.gateway
            True
        """
        return self.gateway.to_basic_block()

    def fixed_rate_noutput_to_ninput(self, noutput_items):
        """
        Return the number of input items that a sync, decim or interp block
        is given to produce noutput_items output items: noutput_items times
        the decimation, divided by the interpolation, plus history() - 1.

            >>> gr.sync_block("s", [numpy.float32], [numpy.float32]).fixed_rate_noutput_to_ninput(8)
            8
            >>> gr.decim_block("d", [numpy.float32], [numpy.float32], 4).fixed_rate_noutput_to_ninput(8)
            32
            >>> gr.interp_block("i", [numpy.float32], [numpy.float32], 4).fixed_rate_noutput_to_ninput(8)
            2
        """
        return int((noutput_items * self._decim / self._interp) + self.gateway.history() - 1)

    def handle_forecast(self, noutput_items, ninputs):
        """
        This is the handler function for forecast calls from
        block_gateway in c++ across pybind11 wrappers

        It returns what forecast() returns; override forecast(), not this
        method.

            >>> gr.basic_block("demo", [numpy.float32], [numpy.float32]).handle_forecast(8, 1)
            [8]
        """
        return self.forecast(noutput_items, ninputs)

        # return ninput_items_required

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

            >>> blk = gr.basic_block("demo", [numpy.float32, numpy.float32], [numpy.float32])
            >>> blk.forecast(8, 2)
            [8, 8]
            >>> blk.set_history(3)
            >>> blk.forecast(8, 2)
            [10, 10]

        A block that needs two input items for an output item:

            >>> class pair_block(gr.basic_block):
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

        if self._block_type != gr.GW_BLOCK_GENERAL:
            r = self.work(ii, oo)
            self.consume_items(r)
        else:
            r = self.general_work(ii, oo)

        return r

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
        raise NotImplementedError("general work not implemented")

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
        raise NotImplementedError("work not implemented")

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

            >>> blk = gr.sync_block("demo", [numpy.float32, numpy.complex64], [numpy.int16])
            >>> list(blk.in_sig())
            [dtype('float32'), dtype('complex64')]
        """
        return self.__in_sig

    def out_sig(self):
        """
        Return the output signature of the block, a py_io_signature.

            >>> blk = gr.sync_block("demo", [numpy.float32, numpy.complex64], [numpy.int16])
            >>> list(blk.out_sig())
            [dtype('int16')]
        """
        return self.__out_sig

    def set_msg_handler(self, which_port, handler_function):
        """
        Set the method that is called for each message that arrives at a
        message input port.

        Args:

        which_port (PMT symbol): the port, registered before with
        message_port_register_in().

        handler_function: a method of this block that takes the message, a
        PMT, as its argument.

        The handler is called in the thread of the block, as the method of
        the block that has the name of handler_function: give it a method
        of the block itself, not a function, a lambda or a method of
        another object. A RuntimeError is raised if the port is not
        registered.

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
            >>> rx.set_msg_handler(pmt.intern("other"), rx.handle_msg)
            Traceback (most recent call last):
                ...
            RuntimeError: attempt to set_msg_handler_pybind() on invalid input message port!
        """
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
    A block without a fixed relation between the numbers of its input and
    output items. It is also the class for blocks that only have message
    ports. A subclass defines general_work(input_items, output_items), see
    gateway_block.general_work(), and may define forecast().

    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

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
    """

    def __init__(self, name, in_sig, out_sig):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.basic_block):
            ...     def __init__(self, gain):
            ...         gr.basic_block.__init__(self, "my_block", [numpy.float32], [numpy.float32])
            ...         self.gain = gain
            >>> my_block(2).name()
            'my_block'
        """
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL
                               )

    def consume_items(self, nitems):
        """
        Does nothing: general_work() of a basic_block consumes its input
        itself, with consume() or consume_each().

            >>> gr.basic_block("demo", [numpy.float32], [numpy.float32]).consume_items(4)
        """
        pass


class sync_block(gateway_block):
    """
    A block that makes one output item for each input item. Sources, which
    have no inputs, and sinks, which have no outputs, are sync blocks too.
    A subclass defines work(input_items, output_items), see
    gateway_block.work().

    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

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
    """

    def __init__(self, name, in_sig, out_sig):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.sync_block):
            ...     def __init__(self, gain):
            ...         gr.sync_block.__init__(self, "my_block", [numpy.float32], [numpy.float32])
            ...         self.gain = gain
            >>> my_block(2).name()
            'my_block'
        """
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_SYNC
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
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    decim (int): number of input items for one output item

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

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
    """

    def __init__(self, name, in_sig, out_sig, decim):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.decim_block):
            ...     def __init__(self, decim):
            ...         gr.decim_block.__init__(self, "my_block", [numpy.float32], [numpy.float32], decim)
            >>> my_block(4).relative_rate()
            0.25
        """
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

            >>> gr.decim_block("demo", [numpy.float32], [numpy.float32], 4).forecast(8, 1)
            [32]
        """
        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]


class interp_block(gateway_block):
    """
    A block that makes interp output items for each input item. A subclass
    defines work(input_items, output_items), see gateway_block.work(); the
    output arrays are interp times as long as the input arrays.

    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    interp (int): number of output items for one input item

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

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
    """

    def __init__(self, name, in_sig, out_sig, interp):
        """
        Make the block; see the docstring of the class for the arguments.
        A subclass calls it first in its own __init__():

            >>> class my_block(gr.interp_block):
            ...     def __init__(self, interp):
            ...         gr.interp_block.__init__(self, "my_block", [numpy.float32], [numpy.float32], interp)
            >>> my_block(4).relative_rate()
            4.0
        """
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

            >>> gr.interp_block("demo", [numpy.float32], [numpy.float32], 4).forecast(8, 1)
            [2]
        """
        # print("{},{},{}".format(noutput_items, ninputs, [self.fixed_rate_noutput_to_ninput(noutput_items)  for ii in range(ninputs)]))

        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]
