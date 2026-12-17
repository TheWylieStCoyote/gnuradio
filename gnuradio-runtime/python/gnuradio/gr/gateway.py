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
import inspect
import sys
import warnings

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
    """Does any class but gateway_block (and object) define the name?"""
    return any(name in vars(klass) for klass in cls.__mro__
               if klass is not gateway_block and klass is not object)


def _block_kind(cls):
    """
    Return (wrapper class name, method called, method not called), or
    None if the kind of block cannot be told from the base classes.
    """
    mro = cls.__mro__
    sync = [k for k in (sync_block, decim_block, interp_block) if k in mro]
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
    kind = _block_kind(cls)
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
        kind = _block_kind(cls)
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
    if method in vars(block):
        return None
    if getattr(cls, method, None) is not getattr(gateway_block, method):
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
# The guts that make this into a gr block
########################################################################


class gateway_block(object):
    """
    Common base of the Python blocks; derive from gr.sync_block,
    gr.decim_block, gr.interp_block or gr.basic_block instead.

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
        try:
            messages = _definition_mistakes(cls)
        except Exception:
            messages = []
        for message in messages:
            _warn_block_definition(message, _in_class_creation)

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

    Define general_work(self, input_items, output_items). A class that
    defines work instead, a general_work or forecast that cannot be
    called by GNU Radio, and a block created without general_work are
    reported as a gr.BlockDefinitionWarning; to silence that, use
    warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)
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

    Define work(self, input_items, output_items). A class that defines
    general_work instead, a work that cannot be called by GNU Radio,
    and a block created without work are reported as a
    gr.BlockDefinitionWarning; to silence that, use
    warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)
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
