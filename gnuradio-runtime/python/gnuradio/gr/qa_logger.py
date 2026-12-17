#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


from gnuradio import gr, gr_unittest

# A logging backend can not be removed again, so there is one for all tests in
# this file; every test uses a logger name of its own to find its messages.
BACKEND = gr.dictionary_logger_backend()
gr.logging().add_default_sink(BACKEND)
ORIGINAL_DEFAULT_LEVEL = gr.logging().default_level()

# name of the method -> lowest level of the logger at which it still logs
LEVEL_METHODS = {
    "trace": gr.log_levels.trace,
    "debug": gr.log_levels.debug,
    "info": gr.log_levels.info,
    "notice": gr.log_levels.info,
    "warn": gr.log_levels.warn,
    "error": gr.log_levels.err,
    "crit": gr.log_levels.critical,
    "alert": gr.log_levels.critical,
    "fatal": gr.log_levels.critical,
    "emerg": gr.log_levels.critical,
}

# Order of severity, and what get_string_level() calls each level
LEVEL_NAMES = [
    (gr.log_levels.trace, "trace"),
    (gr.log_levels.debug, "debug"),
    (gr.log_levels.info, "info"),
    (gr.log_levels.warn, "warning"),
    (gr.log_levels.err, "error"),
    (gr.log_levels.critical, "critical"),
    (gr.log_levels.off, "off"),
]


class str_spy:
    """Formats as "spy", and remembers how often it was formatted"""

    def __init__(self):
        self.calls = 0

    def __str__(self):
        self.calls += 1
        return "spy"


class test_logger(gr_unittest.TestCase):

    def setUp(self):
        # let everything through to the backend; loggers start with this level
        gr.logging().set_default_level(gr.log_levels.trace)
        self.name = self.id()
        self.logger = gr.logger(self.name)

    def tearDown(self):
        gr.logging().set_default_level(ORIGINAL_DEFAULT_LEVEL)

    def logged(self, name=None):
        """Texts logged under the name of this test, oldest first"""
        return [text for _, text in sorted(BACKEND.get_map().get(name or self.name, []))]

    def next_higher(self, level):
        levels = [lvl for lvl, _ in LEVEL_NAMES]
        return levels[levels.index(level) + 1]

    def test_001_single_argument_is_literal(self):
        texts = ["plain", "100% done", "%s", "%d items from %s", "%(key)s", "%", "{} {:d} {0}", "{", "%%"]
        for method in LEVEL_METHODS:
            expected = [f"{method}: {text}" for text in texts]
            for text in expected:
                getattr(self.logger, method)(text)
            self.assertEqual(sorted(self.logged()[-len(expected):]), sorted(expected), method)
        self.assertEqual(len(self.logged()), len(texts) * len(LEVEL_METHODS))

    def test_002_log_single_argument_is_literal(self):
        self.logger.log(gr.log_levels.warn, "100% of %s {}")
        self.assertEqual(self.logged(), ["100% of %s {}"])

    def test_003_keyword_msg(self):
        for method in LEVEL_METHODS:
            getattr(self.logger, method)(msg=f"keyword {method} %s")
        self.logger.log(level=gr.log_levels.info, msg="keyword log %s")
        self.logger.log(gr.log_levels.info, msg="mixed log %s")
        self.logger.exception(msg="keyword exception %s")
        expected = [f"keyword {method} %s" for method in LEVEL_METHODS]
        expected += ["keyword log %s", "mixed log %s", "keyword exception %s"]
        self.assertEqual(sorted(self.logged()), sorted(expected))

    def test_004_percent_arguments(self):
        for method in LEVEL_METHODS:
            getattr(self.logger, method)("%s got %d items from %s", method, 3, "source")
            self.assertEqual(self.logged()[-1], f"{method} got 3 items from source")
        self.assertEqual(len(self.logged()), len(LEVEL_METHODS))

    def test_005_log_percent_arguments(self):
        self.logger.log(gr.log_levels.info, "got %d items from %s", 3, "source")
        self.logger.log(gr.log_levels.critical, "%.1f%% done", 12.34)
        self.assertEqual(sorted(self.logged()), ["12.3% done", "got 3 items from source"])

    def test_006_dict_argument(self):
        self.logger.info("%(count)d items from %(name)s", {"count": 3, "name": "source"})
        self.assertEqual(self.logged(), ["3 items from source"])

    def test_007_dict_argument_as_value(self):
        # as in the standard library: an empty dict is an ordinary argument,
        # and so is a dict if the message does not use %(key)s
        self.logger.info("empty %s", {})
        self.logger.info("value %s", {"a": 1})
        self.assertEqual(sorted(self.logged()), ["empty {}", "value {'a': 1}"])

    def test_008_argument_types(self):
        self.logger.info("%d %5.2f %s %r %x %s %s %s", 7, 2.5, "str", "repr", 255, None, [1, 2], (3, 4))
        self.logger.info("%s", ("a", "tuple"))
        self.logger.info("%s ü %s", "ä", "ö")
        self.assertEqual(sorted(self.logged()),
                         sorted(["7  2.50 str 'repr' ff None [1, 2] (3, 4)", "('a', 'tuple')", "ä ü ö"]))

    def test_009_wrong_arguments_raise(self):
        with self.assertRaises(TypeError):
            self.logger.info("%d and %d", 1)
        with self.assertRaises(TypeError):
            self.logger.info("no placeholder", 1)
        with self.assertRaises(TypeError):
            self.logger.warn("%d", "not a number")
        with self.assertRaises(TypeError):
            self.logger.log(gr.log_levels.err, "%d and %d", 1)
        with self.assertRaises(TypeError):
            self.logger.exception("%d and %d", 1)
        with self.assertRaises(KeyError):
            self.logger.info("%(missing)s", {"present": 1})
        self.assertEqual(self.logged(), [])
        # an exception from formatting an argument reaches the caller as well

        class broken:
            def __str__(self):
                raise RuntimeError("broken __str__")

        with self.assertRaises(RuntimeError):
            self.logger.info("%s", broken())
        self.assertEqual(self.logged(), [])

    def test_010_formatting_skipped_when_disabled(self):
        spy = str_spy()
        for method, level in LEVEL_METHODS.items():
            self.logger.set_level(self.next_higher(level))
            getattr(self.logger, method)("%s", spy)
            self.logger.log(level, "%s", spy)
        self.logger.set_level(gr.log_levels.critical)
        self.logger.exception("%s", spy)
        self.assertEqual(spy.calls, 0)
        self.assertEqual(self.logged(), [])
        # the arguments are not even checked then
        self.logger.error("%d and %d", 1)

        self.logger.set_level(gr.log_levels.info)
        self.logger.info("enabled %s", spy)
        self.assertEqual(spy.calls, 1)
        self.assertEqual(self.logged(), ["enabled spy"])

    def test_011_levels_of_methods(self):
        for method, level in LEVEL_METHODS.items():
            self.logger.set_level(self.next_higher(level))
            getattr(self.logger, method)(f"dropped {method}")
            getattr(self.logger, method)("dropped %s with arguments", method)
            self.logger.set_level(level)
            getattr(self.logger, method)(f"kept {method}")
            getattr(self.logger, method)("kept %s with arguments", method)
        expected = [f"kept {method}" for method in LEVEL_METHODS]
        expected += [f"kept {method} with arguments" for method in LEVEL_METHODS]
        self.assertEqual(sorted(self.logged()), sorted(expected))

    def test_012_non_string_msg_raises(self):
        for msg in (1, None, 2.5, ["list"], ("tuple",), {"a": 1}):
            for method in LEVEL_METHODS:
                with self.assertRaises(TypeError):
                    getattr(self.logger, method)(msg)
                with self.assertRaises(TypeError):
                    getattr(self.logger, method)(msg, "argument")
            with self.assertRaises(TypeError):
                self.logger.log(gr.log_levels.info, msg)
            with self.assertRaises(TypeError):
                self.logger.exception(msg)
        with self.assertRaises(TypeError):
            self.logger.info()
        # a level given by name is accepted (see qa_enums.py), anything else is not
        with self.assertRaises(TypeError):
            self.logger.log(4, "level has to be a gr.log_levels value or a name")
        with self.assertRaises(TypeError):
            self.logger.info("unknown keyword", extra=1)
        self.assertEqual(self.logged(), [])

    def test_013_exception_in_except_block(self):
        try:
            raise ValueError("header is broken")
        except ValueError:
            self.logger.exception("bad header at offset %d", 42)
        (text,) = self.logged()
        lines = text.split("\n")
        self.assertEqual(lines[0], "bad header at offset 42")
        self.assertEqual(lines[1], "Traceback (most recent call last):")
        self.assertEqual(lines[-1], "ValueError: header is broken")
        self.assertIn("test_013_exception_in_except_block", text)
        self.assertIn('raise ValueError("header is broken")', text)

    def test_014_exception_without_arguments_is_literal(self):
        try:
            {}["missing"]
        except KeyError:
            self.logger.exception("100% broken %s {}")
        (text,) = self.logged()
        self.assertTrue(text.startswith("100% broken %s {}\nTraceback (most recent call last):\n"), text)
        self.assertTrue(text.endswith("\nKeyError: 'missing'"), text)

    def test_015_exception_logs_at_error_level(self):
        for level, kept in ((gr.log_levels.critical, False), (gr.log_levels.err, True)):
            self.logger.set_level(level)
            try:
                raise ValueError("value")
            except ValueError:
                self.logger.exception("kept: %s", kept)
        (text,) = self.logged()
        self.assertTrue(text.startswith("kept: True\n"), text)

    def test_016_exception_outside_except_block(self):
        self.logger.exception("nothing is being handled")
        self.logger.exception("still %s", "nothing")
        try:
            raise ValueError("handled before")
        except ValueError:
            pass
        self.logger.exception("handled already")
        self.assertEqual(sorted(self.logged()),
                         ["handled already", "nothing is being handled", "still nothing"])

    def test_017_level_property_get(self):
        for level, name in LEVEL_NAMES:
            self.logger.set_level(level)
            self.assertEqual(self.logger.level, name)
            self.assertEqual(self.logger.level, self.logger.get_string_level())

    def test_018_level_property_set(self):
        for level, name in LEVEL_NAMES:
            self.logger.level = gr.log_levels.trace if level != gr.log_levels.trace else gr.log_levels.off
            self.logger.level = level
            self.assertEqual(self.logger.get_string_level(), name)
            self.logger.level = gr.log_levels.trace if level != gr.log_levels.trace else gr.log_levels.off
            self.logger.level = name
            self.assertEqual(self.logger.get_string_level(), name)
            # round trip
            self.logger.level = self.logger.level
            self.assertEqual(self.logger.level, name)
        # the other names set_level() knows
        for alias, name in (("warn", "warning"), ("notice", "info"), ("crit", "critical"), ("err", "error")):
            self.logger.level = alias
            self.assertEqual(self.logger.level, name)

    def test_019_level_property_takes_effect(self):
        self.logger.level = "warning"
        self.logger.info("dropped")
        self.logger.level = gr.log_levels.debug
        self.logger.debug("kept")
        self.assertEqual(self.logged(), ["kept"])

    def test_020_level_property_invalid_values(self):
        # exactly what set_level() does: an unknown name turns the logger off,
        # anything that is neither a string nor a gr.log_levels value raises
        other = gr.logger(self.name + " set_level")
        for invalid in ("no such level", ""):
            self.logger.level = "info"
            other.set_level("info")
            self.logger.level = invalid
            other.set_level(invalid)
            self.assertEqual(self.logger.level, other.get_string_level())
            self.assertEqual(self.logger.level, "off")
        self.logger.level = "info"
        for invalid in (3, None, 2.5, ["info"]):
            with self.assertRaises(TypeError):
                other.set_level(invalid)
            with self.assertRaises(TypeError):
                self.logger.level = invalid
            self.assertEqual(self.logger.level, "info")
        with self.assertRaises(AttributeError):
            del self.logger.level

    def test_021_set_level_get_string_level_unchanged(self):
        self.assertEqual(self.logger.get_string_level(), "trace")
        for level, name in LEVEL_NAMES:
            self.logger.set_level(level)
            self.assertEqual(self.logger.get_string_level(), name)
            self.logger.set_level(gr.log_levels.info)
            self.logger.set_level(name)
            self.assertEqual(self.logger.get_string_level(), name)
        self.logger.set_level(level=gr.log_levels.err)
        self.assertEqual(self.logger.get_string_level(), "error")
        self.logger.set_level(level="debug")
        self.assertEqual(self.logger.get_string_level(), "debug")

    def test_022_loggers_of_the_package(self):
        # the loggers gr creates itself, and a copy of a logger, have the additions too
        for logger in (gr.log, gr.log_debug, gr.logger(self.logger)):
            self.assertTrue(callable(logger.exception))
            self.assertEqual(logger.level, logger.get_string_level())
        copy = gr.logger(self.logger)
        copy.info("copy got %d", 1)
        self.assertEqual(self.logged(), ["copy got 1"])


if __name__ == "__main__":
    gr_unittest.run(test_logger)
