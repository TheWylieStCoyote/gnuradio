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
import sys
import traceback
import weakref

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
# The guts that make this into a gr block
########################################################################


class gateway_block(object):

    # Weak reference to a top block that asked for the exceptions of this
    # block (gr.top_block(raise_block_errors=True)); None in all other cases.
    _block_error_sink = None

    # True once this block has handed an exception to that top block.
    _block_error_failed = False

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
        if self._block_error_sink is not None:
            return self._guarded_forecast(noutput_items, ninputs)

        return self.forecast(noutput_items, ninputs)

        # return ninput_items_required

    def _guarded_forecast(self, noutput_items, ninputs):
        """
        Do what handle_forecast does, for a block whose top block was
        made with raise_block_errors=True.
        """
        if not self._block_error_failed:
            try:
                return self.forecast(noutput_items, ninputs)
            except Exception as exc:
                if not self._hand_over_block_error(exc, "forecast"):
                    raise
        # Ask for nothing: the scheduler then calls general_work, which
        # ends this block's thread (see _guarded_work).
        return [0] * ninputs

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

        if self._block_error_sink is not None:
            return self._guarded_work(ii, oo)

        if self._block_type != gr.GW_BLOCK_GENERAL:
            r = self.work(ii, oo)
            self.consume_items(r)
        else:
            r = self.general_work(ii, oo)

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
                self.consume_items(r)
            else:
                r = self.general_work(ii, oo)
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
        if self._block_error_sink is not None:
            self._guard_msg_handler(handler_function)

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
