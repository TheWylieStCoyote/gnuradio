#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Runs the PMT example programs, so that they keep working """

import contextlib
import io
import os
import runpy
import unittest

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, os.pardir, 'examples', 'pmt')


class test_pmt_examples(unittest.TestCase):

    def run_example(self, name):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            runpy.run_path(os.path.join(EXAMPLES, name), run_name='__main__')
        return output.getvalue()

    def test_pmt_python_api(self):
        output = self.run_example('pmt_python_api.py')
        for title in ("Conversion", "What to_pmt() accepts", "to_pmt() with a dtype, and strict",
                      "Classes that convert themselves",
                      "Python values as function arguments",
                      "Dicts as mappings", "Dict and list helpers",
                      "Vectors, tuples and uniform vectors as sequences", "Numbers", "Formatting",
                      "numpy arrays", "Serialization", "JSON", "Introspection", "Exceptions", "match statements",
                      "Dataclasses", "TypedDict and NamedTuple", "PDUs", "Stream tags and block methods",
                      "What stays as it was"):
            self.assertIn("== %s ==" % title, output)


if __name__ == '__main__':
    unittest.main()
