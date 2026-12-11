#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import logging
import threading

import numpy

from gnuradio import gr, gr_unittest

# The GNU Radio log backend is global to the process and sinks cannot be
# removed from it again, so a single capturing sink is shared by all tests.
# Every test uses logger names of its own.
_backend = None


def setUpModule():
    global _backend
    _backend = gr.dictionary_logger_backend()
    gr.logging().add_default_sink(_backend)


class counting_handler(gr.logging_handler):
    """Counts the calls of handleError instead of printing to stderr."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.errors = 0

    def handleError(self, record):
        self.errors += 1


class stdlib_logging_source(gr.sync_block):
    """Produces n_items items and logs through the standard library in work()."""

    def __init__(self, py_logger, n_items):
        gr.sync_block.__init__(self, "stdlib logging source", in_sig=[], out_sig=[numpy.float32])
        self.py_logger = py_logger
        self.n_items = n_items
        self.calls = 0

    def work(self, _, output_items):
        if self.nitems_written(0) >= self.n_items:
            return -1
        self.calls += 1
        if self.calls == 1:
            self.py_logger.warning("work called on thread %s", threading.current_thread().name)
        output_items[0][:] = 0
        return len(output_items[0])


class drop_sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "drop sink", in_sig=[numpy.float32], out_sig=[])

    def work(self, input_items, _):
        return len(input_items[0])


class test_logging_handler(gr_unittest.TestCase):
    def setUp(self):
        # Let everything through on the GNU Radio side; loggers created from
        # here on start at trace level, and the backend passes trace as well.
        self.saved_default_level = gr.logging().default_level()
        gr.logging().set_default_level(gr.log_levels.trace)
        self.saved_raise_exceptions = logging.raiseExceptions

        # A private Python logger; the root logger is never touched.
        self.name = "qa_logging_handler." + self.id().split(".")[-1]
        self.py_logger = logging.getLogger(self.name)
        self.py_logger.propagate = False
        self.py_logger.setLevel(1)
        self.handlers = []

    def tearDown(self):
        for py_logger, handler in self.handlers:
            py_logger.removeHandler(handler)
            handler.close()
        self.py_logger.setLevel(logging.NOTSET)
        logging.raiseExceptions = self.saved_raise_exceptions
        gr.logging().set_default_level(self.saved_default_level)

    def attach(self, handler, py_logger=None):
        py_logger = py_logger or self.py_logger
        py_logger.addHandler(handler)
        self.handlers.append((py_logger, handler))
        return handler

    def logged(self, name=None):
        """Texts logged by the GNU Radio logger of that name, oldest first."""
        entries = _backend.get_map().get(name or self.name, ())
        return [text for _, text in sorted(entries)]

    def test_001_levels(self):
        levels = gr.log_levels
        above = {levels.trace: levels.debug, levels.debug: levels.info, levels.info: levels.warn,
                 levels.warn: levels.err, levels.err: levels.critical, levels.critical: levels.off}
        cases = ((1, levels.trace),
                 (logging.DEBUG, levels.debug),
                 (logging.INFO, levels.info),
                 (logging.WARNING, levels.warn),
                 (logging.ERROR, levels.err),
                 (logging.CRITICAL, levels.critical))
        gr_logger = gr.logger(self.name)
        self.attach(gr.logging_handler(gr_logger))
        for py_level, gr_level in cases:
            # A GNU Radio logger at the expected level lets the message pass,
            # at the next higher level it does not: the level is exactly that.
            gr_logger.set_level(above[gr_level])
            self.py_logger.log(py_level, f"dropped {py_level}")
            gr_logger.set_level(gr_level)
            self.py_logger.log(py_level, f"passed {py_level}")
        self.assertEqual(sorted(self.logged()), sorted(f"passed {py_level}" for py_level, _ in cases))

    def test_002_level_ranges(self):
        levels = gr.log_levels
        above = {levels.trace: levels.debug, levels.debug: levels.info, levels.info: levels.warn,
                 levels.warn: levels.err, levels.err: levels.critical, levels.critical: levels.off}
        cases = ((5, levels.trace), (9, levels.trace),
                 (15, levels.debug), (19, levels.debug),
                 (25, levels.info), (29, levels.info),
                 (35, levels.warn), (39, levels.warn),
                 (45, levels.err), (49, levels.err),
                 (55, levels.critical), (1000, levels.critical))
        gr_logger = gr.logger(self.name)
        self.attach(gr.logging_handler(gr_logger))
        for py_level, gr_level in cases:
            gr_logger.set_level(above[gr_level])
            self.py_logger.log(py_level, f"dropped {py_level}")
            gr_logger.set_level(gr_level)
            self.py_logger.log(py_level, f"passed {py_level}")
        self.assertEqual(sorted(self.logged()), sorted(f"passed {py_level}" for py_level, _ in cases))

    def test_003_custom_level_name(self):
        verbose = 15
        logging.addLevelName(verbose, "QA_LOGGING_HANDLER_VERBOSE")
        gr_logger = gr.logger(self.name)
        self.attach(gr.logging_handler(gr_logger))
        self.py_logger.log(verbose, "custom level")
        gr_logger.set_level(gr.log_levels.info)
        self.py_logger.log(verbose, "custom level, is a debug message")
        self.assertEqual(self.logged(), ["custom level"])

    def test_004_logger_name_carried_over(self):
        handler = self.attach(gr.logging_handler())
        child_a = logging.getLogger(self.name + ".demod")
        child_b = logging.getLogger(self.name + ".sync.timing")
        child_a.warning("from a")
        child_b.warning("from b")
        child_a.warning("from a again")
        self.py_logger.warning("from parent")
        self.assertEqual(self.logged(self.name + ".demod"), ["from a", "from a again"])
        self.assertEqual(self.logged(self.name + ".sync.timing"), ["from b"])
        self.assertEqual(self.logged(), ["from parent"])
        # one cached GNU Radio logger per Python logger name
        self.assertEqual(sorted(handler._loggers),
                         sorted([self.name, self.name + ".demod", self.name + ".sync.timing"]))
        self.assertIsInstance(handler._loggers[self.name], gr.logger)

    def test_005_fixed_logger_object(self):
        target = self.name + ".target"
        self.attach(gr.logging_handler(logger=gr.logger(target)))
        self.py_logger.info("one")
        logging.getLogger(self.name + ".child").error("two")
        self.assertEqual(self.logged(target), ["one", "two"])
        self.assertEqual(self.logged(), [])
        self.assertEqual(self.logged(self.name + ".child"), [])

    def test_006_fixed_logger_name(self):
        target = self.name + ".named target"
        self.attach(gr.logging_handler(target))
        self.py_logger.info("one")
        logging.getLogger(self.name + ".child").error("two")
        self.assertEqual(self.logged(target), ["one", "two"])
        self.assertEqual(self.logged(), [])

    def test_007_invalid_logger_argument(self):
        for invalid in (42, 1.5, b"bytes", object(), logging.getLogger(self.name), ["a"]):
            with self.assertRaises(TypeError, msg=repr(invalid)):
                gr.logging_handler(invalid)
            with self.assertRaises(TypeError, msg=repr(invalid)):
                gr.logging_handler(logger=invalid)

    def test_008_constructor_defaults(self):
        handler = gr.logging_handler()
        self.assertIsInstance(handler, logging.Handler)
        self.assertEqual(handler.level, logging.NOTSET)
        self.assertEqual(gr.logging_handler(level=logging.ERROR).level, logging.ERROR)
        self.assertEqual(gr.logging_handler(None, logging.WARNING).level, logging.WARNING)

    def test_009_percent_args_applied(self):
        self.attach(gr.logging_handler())
        self.py_logger.warning("lost lock at %d", 1234)
        self.py_logger.info("%s has %.2f dB at %d %s", "ch0", 3.14159, 100, "Hz")
        self.assertEqual(self.logged(), ["lost lock at 1234", "ch0 has 3.14 dB at 100 Hz"])

    def test_010_text_is_literal(self):
        texts = ["braces {} here", "index {0} and {name}", "lone { brace", "lone } brace", "{{doubled}}",
                 "{:>10}", "percent %s %d %(key)s 100%", "", "back\\slash"]
        handler = self.attach(counting_handler())
        for text in texts:
            # no arguments: the standard library leaves the "%" alone
            self.py_logger.info(text)
        self.py_logger.info("%s", "argument with {} and {0} and %s")
        self.assertEqual(handler.errors, 0)
        self.assertEqual(sorted(self.logged()), sorted(texts + ["argument with {} and {0} and %s"]))

    def test_011_custom_formatter(self):
        handler = self.attach(gr.logging_handler())
        handler.setFormatter(logging.Formatter("[%(levelname)s/%(name)s] %(message)s {}"))
        self.py_logger.error("value %d", 7)
        self.assertEqual(self.logged(), [f"[ERROR/{self.name}] value 7 {{}}"])

    def test_012_traceback_included(self):
        self.attach(gr.logging_handler())
        try:
            1 / 0
        except ZeroDivisionError:
            self.py_logger.exception("computation failed")
        logged = self.logged()
        # all lines form a single GNU Radio log entry
        self.assertEqual(len(logged), 1)
        lines = logged[0].split("\n")
        self.assertEqual(lines[0], "computation failed")
        self.assertEqual(lines[1], "Traceback (most recent call last):")
        self.assertTrue(lines[-1].startswith("ZeroDivisionError"), lines[-1])
        self.assertGreater(len(lines), 3)

    def test_013_handler_level_filters(self):
        handler = self.attach(gr.logging_handler(level=logging.WARNING))
        self.py_logger.info("info, dropped")
        self.py_logger.warning("warning, passed")
        handler.setLevel(logging.ERROR)
        self.py_logger.warning("warning, dropped")
        self.py_logger.error("error, passed")
        self.assertEqual(self.logged(), ["warning, passed", "error, passed"])

    def test_014_python_logger_level_filters(self):
        self.attach(gr.logging_handler())
        self.py_logger.setLevel(logging.WARNING)
        self.py_logger.info("info, dropped")
        self.py_logger.warning("warning, passed")
        self.assertEqual(self.logged(), ["warning, passed"])

    def test_015_gnuradio_level_filters_and_is_not_changed(self):
        # New GNU Radio loggers take the default level; the handler leaves it
        # alone, so both sides have to let a message through.
        gr.logging().set_default_level(gr.log_levels.warn)
        handler = self.attach(gr.logging_handler())
        self.py_logger.debug("debug, dropped by GNU Radio")
        self.py_logger.info("info, dropped by GNU Radio")
        self.py_logger.warning("warning, passed")
        self.assertEqual(self.logged(), ["warning, passed"])
        self.assertEqual(handler._loggers[self.name].get_string_level(), "warning")
        self.assertEqual(gr.logging().default_level(), gr.log_levels.warn)

        # Lowering the GNU Radio side: the backend and the existing logger.
        gr.logging().set_default_level(gr.log_levels.debug)
        self.py_logger.debug("debug, still dropped by the logger")
        handler._loggers[self.name].set_level("debug")
        self.py_logger.debug("debug, passed")
        self.assertEqual(self.logged(), ["warning, passed", "debug, passed"])

        # A fixed logger keeps the level it was given.
        fixed = gr.logger(self.name + ".fixed")
        fixed.set_level(gr.log_levels.err)
        self.attach(gr.logging_handler(fixed))
        self.py_logger.warning("warning, dropped by the fixed logger")
        self.assertEqual(fixed.get_string_level(), "error")
        self.assertEqual(self.logged(self.name + ".fixed"), [])

    def test_016_unicode(self):
        texts = ["Grüße, Müller", "φ = 2π·f·t", "信号", "emoji \U0001f4e1 antenna", "nul \x00 byte"]
        handler = self.attach(counting_handler())
        for text in texts:
            self.py_logger.info(text)
        self.assertEqual(handler.errors, 0)
        self.assertEqual(sorted(self.logged()), sorted(texts))

        name = self.name + ".Empfänger"
        logging.getLogger(name).info("unicode logger name")
        self.assertEqual(self.logged(name), ["unicode logger name"])

    def test_017_emit_never_raises(self):
        logging.raiseExceptions = False
        handler = self.attach(counting_handler())

        # formatting the record fails
        self.py_logger.info("%d items", "not a number")
        self.assertEqual(handler.errors, 1)
        self.py_logger.info("too many arguments", 1, 2)
        self.assertEqual(handler.errors, 2)

        # the text cannot be passed to the GNU Radio logger
        self.py_logger.info("lone surrogate \ud800")
        self.assertEqual(handler.errors, 3)

        # the formatter does not return a string
        class broken_formatter(logging.Formatter):
            def format(self, record):
                return 42

        handler.setFormatter(broken_formatter())
        self.py_logger.info("not a string")
        self.assertEqual(handler.errors, 4)
        handler.setFormatter(None)

        # emit() called directly, with the standard error handling
        plain = gr.logging_handler(self.name)
        record = self.py_logger.makeRecord(self.name, logging.INFO, __file__, 1, "%d", ("x",), None)
        plain.emit(record)
        plain.close()

        self.assertEqual(self.logged(), [])
        self.py_logger.info("still working")
        self.assertEqual(self.logged(), ["still working"])
        self.assertEqual(handler.errors, 4)

    def test_018_threads(self):
        n_threads = 8
        n_messages = 50
        handler = self.attach(counting_handler())
        barrier = threading.Barrier(n_threads)

        def run(index):
            py_logger = logging.getLogger(f"{self.name}.t{index % 4}")
            barrier.wait()
            for count in range(n_messages):
                py_logger.info("thread %d message %d", index, count)

        threads = [threading.Thread(target=run, args=(index,)) for index in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(handler.errors, 0)
        self.assertEqual(len(handler._loggers), 4)
        for name_index in range(4):
            expected = [f"thread {index} message {count}"
                        for index in range(n_threads) if index % 4 == name_index
                        for count in range(n_messages)]
            self.assertEqual(sorted(self.logged(f"{self.name}.t{name_index}")), sorted(expected))

    def test_019_namespace(self):
        # In the gr namespace "logging" is the bound C++ class, not the
        # standard library module that the handler's module imports.
        self.assertIs(gr.logging, gr.gr_python.logging)
        self.assertIsNot(gr.logging, logging)
        self.assertIsInstance(gr.logging, type)
        self.assertEqual(gr.logging().default_level(), gr.log_levels.trace)
        self.assertIs(gr.logger, gr.gr_python.logger)

        self.assertEqual(gr._logging_handler.__all__, ["logging_handler"])
        self.assertIs(gr.logging_handler, gr._logging_handler.logging_handler)
        self.assertTrue(issubclass(gr.logging_handler, logging.Handler))
        # nothing else of the module is visible in gr
        leaked = [name for name, value in vars(gr._logging_handler).items()
                  if not name.startswith("__") and name != "logging_handler" and
                  vars(gr).get(name) is value]
        self.assertEqual(leaked, [])

    def test_020_not_installed_automatically(self):
        candidates = [logging.getLogger()] + [
            py_logger for py_logger in logging.Logger.manager.loggerDict.values()
            if isinstance(py_logger, logging.Logger)]
        for py_logger in candidates:
            for handler in py_logger.handlers:
                self.assertNotIsInstance(handler, gr.logging_handler, py_logger.name)

    def test_021_python_block(self):
        self.attach(gr.logging_handler())
        tb = gr.top_block()
        # keep references to the Python blocks as long as the flowgraph lives
        src = stdlib_logging_source(self.py_logger, 10**5)
        snk = drop_sink()
        tb.connect(src, snk)
        tb.run()
        logged = self.logged()
        self.assertEqual(len(logged), 1)
        self.assertTrue(logged[0].startswith("work called on thread "), logged[0])
        self.assertNotEqual(logged[0], "work called on thread " + threading.current_thread().name)
        self.assertGreaterEqual(src.calls, 1)
        del tb, src, snk


if __name__ == "__main__":
    gr_unittest.run(test_logging_handler)
