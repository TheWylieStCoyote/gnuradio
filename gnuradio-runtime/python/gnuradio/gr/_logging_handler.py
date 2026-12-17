#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
Bridge from Python's standard ``logging`` module to GNU Radio's logger.
"""

# Note: in the namespace of the gnuradio.gr package, the name "logging" is the
# bound C++ class gr::logging. Here, in this private module, it is the standard
# library module. __all__ keeps the latter from leaking into gnuradio.gr.
import logging

from .gr_python import logger as _gr_logger

__all__ = ['logging_handler']


def _method_name(levelno):
    """Name of the gr.logger method used for a stdlib numeric level."""
    if levelno < logging.DEBUG:
        return 'trace'
    if levelno < logging.INFO:
        return 'debug'
    if levelno < logging.WARNING:
        return 'info'
    if levelno < logging.ERROR:
        return 'warn'
    if levelno < logging.CRITICAL:
        return 'error'
    return 'crit'


class logging_handler(logging.Handler):
    """
    A ``logging.Handler`` that forwards records of Python's standard
    ``logging`` module to GNU Radio loggers (``gr.logger``), so that messages
    of Python blocks, applications and libraries end up in the GNU Radio log
    (the console and every other sink the application added).

    The handler is never installed automatically; add it where it is wanted::

        import logging
        from gnuradio import gr

        logging.getLogger().addHandler(gr.logging_handler())
        logging.getLogger("my_app.demod").warning("lost lock at %d", 1234)
        # appears in the GNU Radio log as a warning of logger "my_app.demod"

    Args:
        logger: where the records go.
            ``None`` (default): to a ``gr.logger`` named like the Python logger
            that produced the record (``record.name``). These loggers are
            created on first use and kept in the handler, one per distinct
            Python logger name seen; they take the GNU Radio default level that
            is in effect when they are created.
            A ``gr.logger`` (for example a block's ``self.logger``): every
            record goes to that logger.
            A ``str``: short for ``gr.logger(that_name)``.
            Anything else raises ``TypeError``.
        level: the handler's own threshold, as for every ``logging.Handler``.

    The level of a record (``record.levelno``) selects the method of
    ``gr.logger``. Ranges are used, so custom numeric levels work as well:

    ======================  ==============  =================
    Python level            numeric         ``gr.logger``
    ======================  ==============  =================
    below ``DEBUG``         less than 10    ``trace``
    ``DEBUG``               10 to 19        ``debug``
    ``INFO``                20 to 29        ``info``
    ``WARNING``             30 to 39        ``warn``
    ``ERROR``               40 to 49        ``error``
    ``CRITICAL`` and above  50 and more     ``crit``
    ======================  ==============  =================

    (GNU Radio's ``notice`` is a deprecated alias of ``info``, and ``alert``,
    ``fatal`` and ``emerg`` are aliases of ``crit``; they need no row.)

    The text is ``self.format(record)``: the result of the formatter set with
    ``setFormatter``, or else the message with its ``%`` arguments applied,
    followed by the traceback if the record carries exception information. It
    is logged literally; ``{}`` or ``%s`` left in it are not interpreted. Text
    of several lines (a traceback) is logged as one GNU Radio log entry: the
    first line carries the usual prefix, the following lines are printed as
    they are.

    Filtering happens twice, and a message has to pass both. First Python's
    side: the level of the Python logger and the level of this handler. Then
    GNU Radio's side: the level of the ``gr.logger`` and the level of the GNU
    Radio log backend, both of which default to the ``log_level`` preference
    (``info`` unless configured otherwise). The handler changes no levels. To
    see debug messages lower both sides, for example::

        logging.getLogger().setLevel(logging.DEBUG)
        gr.logging().set_default_level(gr.log_levels.debug)
        handler = gr.logging_handler()

    ``gr.logging().set_default_level`` lowers the backend and the level new
    loggers start with, so call it before the first record arrives. A
    ``gr.logger`` that exists already keeps its level; lower it as well with
    ``the_logger.set_level("debug")``.

    Nothing flows in the other direction: GNU Radio's own log output is not
    fed into Python's ``logging``, so there is no loop.

        >>> import logging
        >>> handler = gr.logging_handler("my_app", level=logging.WARNING)
        >>> isinstance(handler, logging.Handler), handler.level == logging.WARNING
        (True, True)
        >>> log = logging.getLogger("my_app.quiet")
        >>> log.addHandler(handler)
        >>> log.info("below the level of the handler: not passed on")
        >>> log.removeHandler(handler)
    """

    def __init__(self, logger=None, level=logging.NOTSET):
        """
        Make the handler; see the docstring of the class for logger and
        level.

            >>> gr.logging_handler(42)
            Traceback (most recent call last):
                ...
            TypeError: logger must be None, a gr.logger or a str, not int
        """
        if isinstance(logger, str):
            logger = _gr_logger(logger)
        elif logger is not None and not isinstance(logger, _gr_logger):
            raise TypeError(
                f"logger must be None, a gr.logger or a str, not {type(logger).__name__}")
        super().__init__(level)
        self._logger = logger
        # Python logger name -> gr.logger; only used if no logger was given.
        # Grows with the number of distinct logger names, like the dictionary
        # of loggers the logging module keeps itself.
        self._loggers = {}

    def _logger_for(self, name):
        if self._logger is not None:
            return self._logger
        try:
            return self._loggers[name]
        except KeyError:
            logger = self._loggers[name] = _gr_logger(name)
            return logger

    def emit(self, record):
        """Log the formatted record through the GNU Radio logger."""
        try:
            msg = self.format(record)
            logger = self._logger_for(record.name)
            getattr(logger, _method_name(record.levelno))(msg)
        except Exception:
            self.handleError(record)
