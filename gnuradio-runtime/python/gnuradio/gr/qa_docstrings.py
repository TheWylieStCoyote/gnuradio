#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Runs the examples in the docstrings of the gr package, and checks that there are docstrings """

import doctest
import importlib
import inspect
import time

import numpy
import pmt
from gnuradio import gr, gr_unittest

# gr.top_block and gr.hier_block2 are the classes, not the modules of that
# name, so the modules are looked up by their full names.
MODULE_NAMES = ('exceptions', 'top_block', 'hier_block2', 'gateway', 'tag_utils', 'packet_utils', 'pubsub',
                'adapters', 'block_methods', 'connect_syntax', 'function_blocks', '_deprecation', '_logging_handler',
                '_test_helpers', '_timer', '_version', '_msg_types', 'tag_keys', 'declared_tags',
                '_port_attributes')
MODULES = (gr,) + tuple(importlib.import_module('gnuradio.gr.' + name) for name in MODULE_NAMES)

# Functions and methods that are allowed to have no docstring. Besides
# these, only names with a single leading underscore are not checked.
EXEMPT = {
    'gnuradio.gr.gateway.py_io_signature.__hash__',
    'gnuradio.gr.pubsub.pubsub.__init__',
    'gnuradio.gr.pubsub.pubsub.__missing__',
    'gnuradio.gr.tag_utils.PythonTag.__init__',
}


def is_private(name):
    return name.startswith('_') and not (name.startswith('__') and name.endswith('__'))


def python_objects(module):
    """ The functions, classes and methods written in Python in a module, with their full names """
    for name, obj in vars(module).items():
        if is_private(name) or getattr(obj, '__module__', None) != module.__name__:
            continue
        full_name = "%s.%s" % (module.__name__, name)
        if inspect.isfunction(obj):
            yield full_name, obj
        elif inspect.isclass(obj):
            yield full_name, obj
            for member_name, member in vars(obj).items():
                if is_private(member_name):
                    continue
                if inspect.isfunction(member) or isinstance(member, (property, staticmethod, classmethod)):
                    yield "%s.%s" % (full_name, member_name), member


class test_docstrings(gr_unittest.TestCase):

    def test_examples(self):
        # all examples can use these, whatever their module imports
        extraglobs = {'gr': gr, 'numpy': numpy, 'pmt': pmt, 'time': time, 'packet_utils': gr.packet_utils}
        for module in MODULES:
            with self.subTest(module=module.__name__):
                failed, attempted = doctest.testmod(module, extraglobs=extraglobs)
                self.assertEqual(failed, 0)
                self.assertGreater(attempted, 0)

    def test_modules_have_docstrings(self):
        for module in MODULES:
            self.assertTrue(inspect.getdoc(module), module.__name__)

    def test_python_objects_have_docstrings(self):
        # everything public that is written in Python; the docstrings of the
        # wrapped C++ classes are made from the C++ headers at build time.
        # __doc__ is used, not inspect.getdoc(), which would find the
        # docstring of a base class for a method that has none.
        checked = set()
        for module in MODULES:
            for full_name, obj in python_objects(module):
                checked.add(full_name)
                if full_name in EXEMPT:
                    continue
                doc = obj.__doc__
                self.assertTrue(doc and doc.strip(), full_name)
        self.assertGreater(len(checked), 60)
        # an exemption that no longer names anything should be removed
        self.assertEqual(EXEMPT - checked, set())

    def test_connect_examples_are_found(self):
        # connect() and its relatives are wrapped by decorators; make sure
        # doctest still finds their examples
        tests = doctest.DocTestFinder().find(importlib.import_module('gnuradio.gr.hier_block2'))
        found = {test.name.split('.')[-1] for test in tests if test.examples}
        for name in ('connect', 'disconnect', 'msg_connect', 'msg_disconnect'):
            self.assertIn(name, found)


if __name__ == '__main__':
    gr_unittest.run(test_docstrings)
