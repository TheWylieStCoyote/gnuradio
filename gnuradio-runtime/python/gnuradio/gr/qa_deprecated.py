#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import contextlib
import copy
import inspect
import io
import linecache
import os
import pickle
import sys
import warnings
from unittest import mock

import gnuradio
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import _deprecation, packet_utils


def next_line():
    """Line number of the line following the caller's line."""
    return sys._getframe(1).f_lineno + 1


@gr.deprecated("use new_function() instead", since="3.11")
def old_function(a, b=2, *args, **kwargs):
    """Add two numbers.

    The second one is optional.
    """
    return (a, b, args, kwargs)


@gr.deprecated("use something else")
def old_undocumented():
    return 42


@gr.deprecated("use new_class instead", since="3.11")
class old_class(object):
    """An old class."""

    def __init__(self, value=0):
        self.value = value


class new_radio(object):

    def set_frequency(self, f):
        return 2 * f

    @gr.deprecated("use set_frequency() instead", since="3.11")
    def set_freq(self, f):
        return self.set_frequency(f)

    @classmethod
    @gr.deprecated("use make() instead")
    def create(cls):
        return cls()

    @gr.deprecated("use make() instead")
    @classmethod
    def create_reversed(cls):
        return cls()

    @staticmethod
    @gr.deprecated("use ratio() instead")
    def rate(a, b):
        return a / b

    @gr.deprecated("use ratio() instead")
    @staticmethod
    def rate_reversed(a, b):
        return a / b

    @property
    @gr.deprecated("use frequency instead")
    def freq(self):
        return 7


class test_deprecated(gr_unittest.TestCase):

    def record(self, action="always"):
        """Context manager recording warnings; nothing reaches stderr."""
        recorder = warnings.catch_warnings(record=True)
        caught = recorder.__enter__()
        self.addCleanup(recorder.__exit__, None, None, None)
        warnings.simplefilter(action)
        return caught

    def assertOneWarning(self, caught, lineno, category=DeprecationWarning):
        self.assertEqual(len(caught), 1, [str(w.message) for w in caught])
        self.assertIs(caught[0].category, category)
        self.assertEqual(caught[0].filename, __file__)
        self.assertEqual(caught[0].lineno, lineno)
        return str(caught[0].message)

    def test_001_message_with_since(self):
        caught = self.record()
        line = next_line()
        new_radio().set_freq(1)
        text = self.assertOneWarning(caught, line)
        self.assertEqual(text, "set_freq() is deprecated since GNU Radio 3.11: use set_frequency() instead")

    def test_002_message_without_since(self):
        caught = self.record()
        line = next_line()
        old_undocumented()
        text = self.assertOneWarning(caught, line)
        self.assertEqual(text, "old_undocumented() is deprecated: use something else")

    def test_003_custom_category(self):
        @gr.deprecated("use g() instead", category=FutureWarning)
        def f():
            return 1

        caught = self.record()
        line = next_line()
        f()
        self.assertOneWarning(caught, line, FutureWarning)

    def test_004_function_call_passes_through(self):
        caught = self.record()
        line = next_line()
        result = old_function(1, 3, 4, key=5)
        self.assertOneWarning(caught, line)
        self.assertEqual(result, (1, 3, (4,), {'key': 5}))
        self.assertEqual(old_function(1)[1], 2)

    def test_005_exception_passes_through(self):
        @gr.deprecated("do not divide")
        def divide(a, b):
            return a / b

        caught = self.record()
        with self.assertRaises(ZeroDivisionError):
            line = next_line()
            divide(1, 0)
        self.assertOneWarning(caught, line)

    def test_006_method(self):
        radio = new_radio()
        caught = self.record()
        line = next_line()
        result = radio.set_freq(21)
        self.assertOneWarning(caught, line)
        self.assertEqual(result, 42)

    def test_007_classmethod(self):
        for name in ("create", "create_reversed"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                line = next_line()
                result = getattr(new_radio, name)()
            text = self.assertOneWarning(caught, line)
            self.assertEqual(text, f"{name}() is deprecated: use make() instead")
            self.assertIsInstance(result, new_radio)

    def test_008_staticmethod(self):
        for owner in (new_radio, new_radio()):
            for name in ("rate", "rate_reversed"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    line = next_line()
                    result = getattr(owner, name)(6, 3)
                text = self.assertOneWarning(caught, line)
                self.assertEqual(text, f"{name}() is deprecated: use ratio() instead")
                self.assertEqual(result, 2)

    def test_009_property(self):
        radio = new_radio()
        caught = self.record()
        line = next_line()
        result = radio.freq
        self.assertOneWarning(caught, line)
        self.assertEqual(result, 7)

    def test_010_metadata(self):
        self.assertEqual(old_function.__name__, "old_function")
        self.assertEqual(old_function.__qualname__, "old_function")
        self.assertEqual(old_function.__module__, __name__)
        self.assertEqual(new_radio.set_freq.__qualname__, "new_radio.set_freq")
        self.assertEqual(old_function.__deprecated__, "use new_function() instead")
        self.assertEqual(new_radio.rate_reversed.__deprecated__, "use ratio() instead")
        self.assertTrue(inspect.isfunction(old_function.__wrapped__))
        self.assertEqual(str(inspect.signature(old_function)), "(a, b=2, *args, **kwargs)")

    def test_011_docstring_note(self):
        self.assertEqual(
            old_function.__doc__,
            "Deprecated since GNU Radio 3.11: use new_function() instead\n"
            "\n"
            "Add two numbers.\n"
            "\n"
            "The second one is optional.")
        self.assertEqual(old_function.__wrapped__.__doc__.splitlines()[0], "Add two numbers.")

    def test_012_missing_docstring(self):
        self.assertEqual(old_undocumented.__doc__, "Deprecated: use something else")
        self.assertIsNone(old_undocumented.__wrapped__.__doc__)

    def test_013_class_instantiation(self):
        caught = self.record()
        line = next_line()
        obj = old_class(3)
        text = self.assertOneWarning(caught, line)
        self.assertEqual(text, "old_class() is deprecated since GNU Radio 3.11: use new_class instead")
        self.assertEqual(obj.value, 3)

    def test_014_class_stays_a_class(self):
        self.assertTrue(inspect.isclass(old_class))
        self.assertEqual(old_class.__name__, "old_class")
        self.assertEqual(old_class.__qualname__, "old_class")
        self.assertEqual(old_class.__init__.__qualname__, "old_class.__init__")
        self.assertEqual(old_class.__deprecated__, "use new_class instead")
        self.assertEqual(old_class.__doc__,
                         "Deprecated since GNU Radio 3.11: use new_class instead\n\nAn old class.")
        self.record()
        self.assertIsInstance(old_class(), old_class)
        self.assertIs(type(old_class()), old_class)

    def test_015_class_pickle_and_copy(self):
        self.record()
        obj = old_class(5)
        data = pickle.dumps(obj)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = pickle.loads(data)
            copied = copy.copy(obj)
        self.assertEqual(caught, [])
        self.assertIs(type(loaded), old_class)
        self.assertEqual(loaded.value, 5)
        self.assertEqual(copied.value, 5)
        self.assertIs(pickle.loads(pickle.dumps(old_class)), old_class)

    def test_016_subclass_instantiation(self):
        class inheriting(old_class):
            pass

        class calling_super(old_class):
            def __init__(self):
                self.line = next_line()
                super().__init__(8)

        class not_calling_super(old_class):
            def __init__(self):
                self.value = 9

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = next_line()
            obj = inheriting(7)
        text = self.assertOneWarning(caught, line)
        self.assertEqual(text, "old_class() is deprecated since GNU Radio 3.11: use new_class instead")
        self.assertIsInstance(obj, old_class)
        self.assertEqual(obj.value, 7)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = calling_super()
        self.assertOneWarning(caught, obj.line)
        self.assertEqual(obj.value, 8)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = not_calling_super()
        self.assertEqual(caught, [])
        self.assertEqual(obj.value, 9)

    def test_017_class_without_init(self):
        @gr.deprecated("use something else")
        class plain(object):
            pass

        @gr.deprecated("use something else")
        class point(tuple):
            def __new__(cls, x, y):
                return super().__new__(cls, (x, y))

        caught = self.record()
        plain()
        self.assertEqual(point(1, y=2), (1, 2))
        self.assertEqual([str(w.message) for w in caught],
                         ["plain() is deprecated: use something else",
                          "point() is deprecated: use something else"])
        with self.assertRaises(TypeError):
            plain(1)

    def test_018_warning_as_error(self):
        calls = []

        @gr.deprecated("use g() instead")
        def f():
            calls.append(1)

        self.record("error")
        with self.assertRaisesRegex(DeprecationWarning, r"^f\(\) is deprecated: use g\(\) instead$"):
            f()
        with self.assertRaises(DeprecationWarning):
            old_class()
        self.assertEqual(calls, [])

    def test_019_default_filter_once_per_location(self):
        @gr.deprecated("use g() instead")
        def f():
            pass

        caught = self.record("default")
        for _ in range(3):
            f()
        self.assertEqual(len(caught), 1)
        f()
        self.assertEqual(len(caught), 2)

    def test_020_invalid_arguments(self):
        with self.assertRaises(TypeError):
            @gr.deprecated
            def no_parentheses():
                pass
        with self.assertRaises(TypeError):
            gr.deprecated(None)
        with self.assertRaises(TypeError):
            gr.deprecated("message", since=3.11)
        with self.assertRaises(TypeError):
            gr.deprecated("message", category=DeprecationWarning("instance"))
        with self.assertRaises(TypeError):
            gr.deprecated("message", category=ValueError)
        with self.assertRaises(TypeError):
            gr.deprecated("message", "3.11")
        with self.assertRaises(TypeError):
            gr.deprecated("message")(property(lambda self: 1))
        with self.assertRaises(TypeError):
            gr.warn_deprecated(b"message")

    def test_021_no_warning_at_decoration(self):
        caught = self.record()

        @gr.deprecated("use g() instead", since="3.11")
        def f():
            pass

        @gr.deprecated("use other instead")
        class c(object):
            @gr.deprecated("use n() instead")
            def m(self):
                pass

        self.assertEqual(caught, [])

    def test_022_warn_deprecated(self):
        caught = self.record()
        line = next_line()
        gr.warn_deprecated("the mode 'x' is deprecated, use 'y'", stacklevel=1)
        text = self.assertOneWarning(caught, line)
        self.assertEqual(text, "the mode 'x' is deprecated, use 'y'")
        del caught[:]

        line = next_line()
        gr.warn_deprecated("use 'y'", since="3.11", category=FutureWarning, stacklevel=1)
        text = self.assertOneWarning(caught, line, FutureWarning)
        self.assertEqual(text, "Deprecated since GNU Radio 3.11: use 'y'")

    def test_023_warn_deprecated_stacklevel(self):
        def helper(mode=None, **kwargs):
            if mode is not None:
                gr.warn_deprecated("mode has no effect", **kwargs)

        def outer(**kwargs):
            line = next_line()
            helper(1, **kwargs)
            return line

        caught = self.record()
        line = next_line()
        helper(1)
        self.assertOneWarning(caught, line)
        del caught[:]

        line = next_line()
        inner_line = outer(stacklevel=3)
        self.assertOneWarning(caught, line)
        del caught[:]

        inner_line = outer()
        self.assertOneWarning(caught, inner_line)
        del caught[:]

        helper()
        self.assertEqual(caught, [])

    def test_024_gr_unittest_run_filename(self):
        caught = self.record()
        with mock.patch.object(gr_unittest, "main") as main:
            line = next_line()
            gr_unittest.run(test_deprecated, "test_deprecated.xml")
            text = self.assertOneWarning(caught, line)
            self.assertEqual(text, "Using filename with gr_unittest does no longer have any effect.")
            main.assert_called_once_with(verbosity=1)
            del caught[:]

            gr_unittest.run(test_deprecated, verbosity=2)
            self.assertEqual(caught, [])
            main.assert_called_with(verbosity=2)

    def test_025_namespace(self):
        self.assertEqual(_deprecation.__all__, ['deprecated', 'warn_deprecated'])
        self.assertIs(gr.deprecated, _deprecation.deprecated)
        self.assertIs(gr.warn_deprecated, _deprecation.warn_deprecated)
        # The module's own imports and helpers stay out of gnuradio.gr
        for name in ("inspect", "warnings", "_wrap_function", "_check_arguments"):
            self.assertFalse(hasattr(gr, name), name)


class test_notices(gr_unittest.TestCase):
    """Notices that used to be printed to stdout."""

    def run_package_init_on_windows(self, module, error):
        """
        Run the code of a package's __init__ again, in a scratch namespace,
        the way it runs on Windows when os.add_dll_directory() fails.
        Returns the code object, the warnings and what went to stdout.
        """
        # get_code() also works when only the .pyc is there (build tree)
        code = module.__spec__.loader.get_code(module.__name__)
        scope = {
            '__name__': module.__name__,
            '__package__': module.__name__,
            '__file__': module.__file__,
            '__path__': list(module.__path__),
        }
        stdout = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, \
                contextlib.redirect_stdout(stdout), \
                mock.patch.object(os, "name", "nt"), \
                mock.patch.object(os.path, "exists", return_value=True), \
                mock.patch.object(os, "add_dll_directory", create=True, side_effect=error) as add:
            warnings.simplefilter("always")
            exec(code, scope)
        self.assertEqual(add.call_count, 1)
        return code, add.call_args[0][0], caught, stdout.getvalue()

    def check_dll_directory_notice(self, module):
        code, bin_dir, caught, printed = self.run_package_init_on_windows(module, OSError("no such directory"))
        self.assertEqual(printed, "")
        self.assertEqual(len(caught), 1, [str(w.message) for w in caught])
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertEqual(str(caught[0].message), f"add_dll_directory({bin_dir}): no such directory")
        self.assertEqual(os.path.basename(bin_dir), "bin")
        # Attributed to the package's __init__.py: there is no calling line
        self.assertEqual(caught[0].filename, code.co_filename)
        self.assertTrue(code.co_filename.endswith("__init__.py"), code.co_filename)
        source_line = linecache.getline(caught[0].filename, caught[0].lineno)
        if source_line:  # the source may be missing next to an installed .pyc
            self.assertIn("_warnings.warn('add_dll_directory(", source_line)

    def test_001_gnuradio_dll_directory_notice(self):
        self.check_dll_directory_notice(gnuradio)

    def test_002_pmt_dll_directory_notice(self):
        self.check_dll_directory_notice(pmt)

    def test_003_dll_directory_notice_as_error(self):
        code = pmt.__spec__.loader.get_code("pmt")
        scope = {'__name__': "pmt", '__package__': "pmt", '__file__': pmt.__file__, '__path__': list(pmt.__path__)}
        with warnings.catch_warnings(), \
                mock.patch.object(os, "name", "nt"), \
                mock.patch.object(os.path, "exists", return_value=True), \
                mock.patch.object(os, "add_dll_directory", create=True, side_effect=OSError("boom")):
            warnings.simplefilter("error")
            with self.assertRaisesRegex(RuntimeWarning, r"^add_dll_directory\(.*bin\): boom$"):
                exec(code, scope)

    def test_004_dll_directory_success_is_silent(self):
        code, bin_dir, caught, printed = self.run_package_init_on_windows(pmt, None)
        self.assertEqual(caught, [])
        self.assertEqual(printed, "")

    def test_005_no_new_public_names(self):
        self.assertFalse(hasattr(gnuradio, "warnings"))
        self.assertFalse(hasattr(pmt, "warnings"))

    def test_006_count_bursts_reports_in_exception(self):
        data = list(range(8))
        tags = packet_utils.make_lengthtags([4, 3], [0, 2])
        stdout = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(stdout):
            warnings.simplefilter("always")
            with self.assertRaises(Exception) as raised:
                packet_utils.count_bursts(data, tags, 'length')
        self.assertIs(type(raised.exception), Exception)
        # The old message is still the start of the new one
        self.assertEqual(
            raised.exception.args,
            ("Received packet tag while in packet. Got tag at pos 2 current packet_pos is 1",))
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(caught, [])

    def test_007_count_bursts_unchanged(self):
        data = list(range(10))
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(packet_utils.count_bursts(data, packet_utils.make_lengthtags([3, 3], [0, 3]), 'length'), 1)
            self.assertEqual(packet_utils.count_bursts(data, packet_utils.make_lengthtags([3, 3], [0, 5]), 'length'), 2)
            with self.assertRaisesRegex(ValueError, "^More than one tags with key length with the same offset=0.$"):
                packet_utils.count_bursts(data, packet_utils.make_lengthtags([4, 3], [0, 0]), 'length')
        self.assertEqual(stdout.getvalue(), "")


if __name__ == '__main__':
    gr_unittest.main()
