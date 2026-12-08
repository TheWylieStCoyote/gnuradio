#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Runs the examples in the docstrings of the pmt package, and checks that there are docstrings """

import dataclasses
import doctest
import inspect
import unittest

import numpy
import pmt
from pmt import pmt_dataclass, pmt_extensions, pmt_functions, pmt_json, pmt_pdu, pmt_to_python

MODULES = (pmt, pmt_to_python, pmt_extensions, pmt_functions, pmt_json, pmt_pdu, pmt_dataclass)


class test_pmt_doctest(unittest.TestCase):

    def test_examples(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                # all examples can use these, whatever their module imports
                extraglobs = {'pmt': pmt, 'numpy': numpy, 'dataclasses': dataclasses}
                failed, attempted = doctest.testmod(module, extraglobs=extraglobs)
                self.assertEqual(failed, 0)
                self.assertGreater(attempted, 0)

    def test_modules_have_docstrings(self):
        for module in MODULES:
            self.assertTrue(inspect.getdoc(module), module.__name__)

    def test_python_functions_have_docstrings(self):
        # everything public that is written in Python; the docstrings of the
        # wrapped C++ functions are made from the C++ headers at build time
        for module in MODULES:
            for name, obj in vars(module).items():
                if name.startswith('_') or not (inspect.isfunction(obj) or inspect.isclass(obj)):
                    continue
                if inspect.isclass(obj) and obj.__module__ != module.__name__:
                    continue
                self.assertTrue(inspect.getdoc(obj), "%s.%s" % (module.__name__, name))

    def test_pmt_base_has_docstrings(self):
        self.assertTrue(inspect.getdoc(pmt.pmt_base))
        for name, obj in vars(pmt.pmt_base).items():
            if inspect.isfunction(obj) or isinstance(obj, property):
                self.assertTrue(inspect.getdoc(obj), "pmt_base." + name)


if __name__ == '__main__':
    unittest.main()
