#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import os
import pathlib
import tempfile

from gnuradio import gr, gr_unittest


class fspath_object(object):
    """Path-like object that is not a pathlib.Path"""

    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return self.path


class fspath_raises(object):

    def __fspath__(self):
        raise RuntimeError("no path today")


class fspath_on_instance_only(object):

    def __init__(self, path):
        self.__fspath__ = lambda: path


class test_pathlike(gr_unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.conffile = os.path.join(self.tmpdir.name, "pathlike.conf")
        with open(self.conffile, "w", encoding="utf-8") as f:
            f.write("[PATHLIKE_SECTION]\ncanary=alive\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _canary(self, configfile):
        prefs = gr.prefs()
        self.assertEqual(prefs.get_string("PATHLIKE_SECTION", "canary", "dead"), "dead")
        self.assertIsNone(prefs.add_config_file(configfile))
        return prefs.get_string("PATHLIKE_SECTION", "canary", "dead")

    def _type_error(self, *args, **kwargs):
        with self.assertRaises(TypeError) as cm:
            gr.prefs().add_config_file(*args, **kwargs)
        return str(cm.exception)

    def test_001_str(self):
        self.assertEqual(self._canary(self.conffile), "alive")

    def test_002_str_subclass(self):
        class mystr(str):
            pass
        self.assertEqual(self._canary(mystr(self.conffile)), "alive")

    def test_003_bytes(self):
        # bytes are taken as they are, as before
        self.assertEqual(self._canary(os.fsencode(self.conffile)), "alive")

    def test_004_keyword(self):
        prefs = gr.prefs()
        prefs.add_config_file(configfile=pathlib.Path(self.conffile))
        self.assertEqual(prefs.get_string("PATHLIKE_SECTION", "canary", "dead"), "alive")

    def test_005_pathlib(self):
        self.assertEqual(self._canary(pathlib.Path(self.conffile)), "alive")
        self.assertEqual(self._canary(pathlib.PurePath(self.conffile)), "alive")

    def test_006_fspath_str(self):
        self.assertEqual(self._canary(fspath_object(self.conffile)), "alive")

    def test_007_fspath_bytes(self):
        self.assertEqual(self._canary(fspath_object(os.fsencode(self.conffile))), "alive")

    def test_008_dir_entry(self):
        entries = list(os.scandir(self.tmpdir.name))
        self.assertEqual(len(entries), 1)
        self.assertEqual(self._canary(entries[0]), "alive")

    def test_009_same_result_as_str(self):
        from_str = gr.prefs()
        from_str.add_config_file(self.conffile)
        from_path = gr.prefs()
        from_path.add_config_file(pathlib.Path(self.conffile))
        self.assertEqual(from_str.to_string(), from_path.to_string())

    def test_010_missing_file_is_skipped(self):
        # As with a str: a file that cannot be opened is not an error
        missing = pathlib.Path(self.tmpdir.name) / "does_not_exist.conf"
        self.assertEqual(self._canary(missing), "dead")

    def test_011_wrong_type(self):
        expected = ("add_config_file(): incompatible function arguments. "
                    "The following argument types are supported:\n"
                    "    1. (self: gnuradio.gr.gr_python.prefs, configfile: str) -> None\n"
                    "\n"
                    "Invoked with: ")
        for wrong in (3, 1.5, None, [self.conffile], (self.conffile,), object()):
            msg = self._type_error(wrong)
            self.assertTrue(msg.startswith(expected), msg)
            self.assertTrue(msg.endswith(", " + repr(wrong)), msg)

    def test_012_wrong_argument_count(self):
        self.assertIn("incompatible function arguments", self._type_error())
        self.assertIn("incompatible function arguments",
                      self._type_error(pathlib.Path(self.conffile), 1))
        self.assertIn("incompatible function arguments",
                      self._type_error(filename=pathlib.Path(self.conffile)))

    def test_013_fspath_on_instance_only(self):
        # os.fspath() looks at the type, and so does the binding
        obj = fspath_on_instance_only(self.conffile)
        self.assertRaises(TypeError, os.fspath, obj)
        self.assertIn("incompatible function arguments", self._type_error(obj))

    def test_014_fspath_returns_wrong_type(self):
        obj = fspath_object(3)
        with self.assertRaises(TypeError) as cm:
            os.fspath(obj)
        self.assertEqual(self._type_error(obj), str(cm.exception))

    def test_015_fspath_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no path today"):
            gr.prefs().add_config_file(fspath_raises())

    def test_016_docstring(self):
        doc = gr.prefs.add_config_file.__doc__
        self.assertIn("configfile: str", doc.splitlines()[0])
        self.assertIn("str or os.PathLike", doc)


if __name__ == '__main__':
    gr_unittest.run(test_pathlike)
