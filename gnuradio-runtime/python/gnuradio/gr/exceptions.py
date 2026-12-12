#
# Copyright 2004 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

"""
Exception classes of the gr module.

They are available as gr.NotDAG and gr.CantHappen. GNU Radio itself does
not raise them: the errors of flowgraphs and blocks are reported with the
built-in exceptions, ValueError and RuntimeError mostly, and with these
subclasses of the two, which are made by the C++ bindings and are also in
gr: InvalidPortError, ItemsizeMismatchError, AlreadyConnectedError and
NotConnectedError (ValueErrors raised by connect() and disconnect()),
FlowgraphError and TopBlockStateError (RuntimeErrors raised when a
flowgraph is started or unlocked).

    >>> issubclass(gr.ItemsizeMismatchError, ValueError), issubclass(gr.FlowgraphError, RuntimeError)
    (True, True)
"""


class NotDAG (Exception):
    """
    Not a directed acyclic graph

    A plain subclass of Exception, for code that checks graphs itself:

        >>> try:
        ...     raise gr.NotDAG("the graph has a loop")
        ... except gr.NotDAG as err:
        ...     print(err)
        the graph has a loop
    """
    pass


class CantHappen (Exception):
    """
    Can't happen

    A plain subclass of Exception, for a state that the code rules out:

        >>> issubclass(gr.CantHappen, Exception)
        True
    """
    pass
