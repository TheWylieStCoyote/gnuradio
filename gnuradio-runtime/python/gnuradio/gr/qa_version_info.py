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
from gnuradio.gr import _version

parse = _version._parse_version


class test_version_info(gr_unittest.TestCase):

    def assert_parses(self, table):
        for args, expected in table:
            with self.subTest(args=args):
                result = parse(*args)
                self.assertEqual(tuple(result), expected)
                for number in result[:4]:
                    self.assertIs(type(number), int)
                self.assertIs(type(result.extra), str)

    def test_001_release(self):
        self.assert_parses([
            (('3.10.9.2', '3', '10', '9'), (3, 10, 9, 2, '')),
            (('v3.10.9.2', '3', '10', '9'), (3, 10, 9, 2, '')),
            (('3.8.0.0', '3', '8', '0'), (3, 8, 0, 0, '')),
            (('3.10.12.0', '3', '10', '12'), (3, 10, 12, 0, '')),
        ])

    def test_002_release_candidate(self):
        self.assert_parses([
            (('3.10.0.0-rc1', '3', '10', '0'), (3, 10, 0, 0, 'rc1')),
            (('v3.9.8.0-rc1', '3', '9', '8'), (3, 9, 8, 0, 'rc1')),
            (('3.7.8rc1', '3', '7', '8'), (3, 7, 8, 0, 'rc1')),
        ])

    def test_003_git_describe(self):
        self.assert_parses([
            (('v3.11.0.0git-1239-g285dec2c', '3', '11', '0'), (3, 11, 0, 0, 'git-1239-g285dec2c')),
            (('3.11.0.0git-1239-g285dec2c', '3', '11', '0'), (3, 11, 0, 0, 'git-1239-g285dec2c')),
            (('v3.10.9.2-14-g0123abcd', '3', '10', '9'), (3, 10, 9, 2, '14-g0123abcd')),
            (('v3.10.0.0-rc1-5-g0123abcd', '3', '10', '0'), (3, 10, 0, 0, 'rc1-5-g0123abcd')),
            # VERSION_ABI set to "git": minor_version() is not a number
            (('v3.3git-12-g0123abcd', '3', '3', 'git'), (3, 3, 0, 0, 'git-12-g0123abcd')),
        ])

    def test_004_without_git(self):
        # A development version built from a tarball has no ABI or patch
        # number in the string; the ABI comes from minor_version().
        self.assert_parses([
            (('v3.11-compat-xxx-xunknown', '3', '11', '0'), (3, 11, 0, 0, 'compat-xxx-xunknown')),
            (('v3.10-compat-xxx-xunknown', '3', '10', '7'), (3, 10, 7, 0, 'compat-xxx-xunknown')),
            (('v3.11-120-g0123abcd', '3', '11', '0'), (3, 11, 0, 0, '120-g0123abcd')),
        ])

    def test_005_build_numbers_take_precedence(self):
        # git describe may refer to a tag older than the version being built
        self.assert_parses([
            (('v3.10.0.0git-5000-g0123abcd', '3', '11', '0'), (3, 11, 0, 0, 'git-5000-g0123abcd')),
            (('v3.10.2.0-40-g0123abcd', '3', '10', '3'), (3, 10, 3, 0, '40-g0123abcd')),
        ])

    def test_006_missing_parts(self):
        self.assert_parses([
            (('3.10.9.2',), (3, 10, 9, 2, '')),
            (('v3.11.0.0git-1-g0123abcd', '', '', ''), (3, 11, 0, 0, 'git-1-g0123abcd')),
            (('3', '', '', ''), (3, 0, 0, 0, '')),
            (('3.11', '', '', ''), (3, 11, 0, 0, '')),
            (('3.11.2', '', '', ''), (3, 11, 2, 0, '')),
            (('3.11.', '', '', ''), (3, 11, 0, 0, '')),
            (('3.10.9.2.1', '3', '10', '9'), (3, 10, 9, 2, '1')),
            ((' v3.10.9.2\n', '3', '10', '9'), (3, 10, 9, 2, '')),
        ])

    def test_007_fallback(self):
        self.assert_parses([
            # git checkout without a reachable tag: only the hash is known
            (('g285dec2c', '3', '11', '0'), (3, 11, 0, 0, 'g285dec2c')),
            (('', '3', '11', '0'), (3, 11, 0, 0, '')),
            (('unknown', '3', '11', 'git'), (3, 11, 0, 0, 'unknown')),
            (('version 3.11', '3', '', ''), (3, 0, 0, 0, 'version 3.11')),
            (('v', '', '', ''), (0, 0, 0, 0, 'v')),
            (('garbage', 'x', '-1', '1.5'), (0, 0, 0, 0, 'garbage')),
            (('٣.١', '٣', '²', ''), (0, 0, 0, 0, '٣.١')),
        ])

    def test_008_never_raises(self):
        self.assert_parses([
            ((None, None, None, None), (0, 0, 0, 0, 'None')),
            ((b'3.10.9.2', b'3', 10, 9.0), (0, 0, 0, 0, "b'3.10.9.2'")),
            ((3.11, '3', '11', '0'), (3, 11, 0, 0, '')),
            (('9' * 5000, '3', '11', '0'), (3, 11, 0, 0, '9' * 5000)),
            (('3.11.0.0', '9' * 5000, '11', '0'), (0, 0, 0, 0, '3.11.0.0')),
        ])

    def test_009_agrees_with_version_functions(self):
        self.assertEqual(gr.version_info.major, int(gr.major_version()))
        self.assertEqual(gr.version_info.api, int(gr.api_version()))
        if gr.minor_version().isdigit():
            self.assertEqual(gr.version_info.abi, int(gr.minor_version()))
        else:
            self.assertEqual(gr.version_info.abi, 0)
        self.assertEqual(gr.version_info,
                         parse(gr.version(), gr.major_version(), gr.api_version(), gr.minor_version()))

    def test_010_version_string(self):
        self.assertIs(type(gr.__version__), str)
        version = gr.version()
        if version.startswith('v') and version[1:2].isdigit():
            self.assertEqual('v' + gr.__version__, version)
        else:
            self.assertEqual(gr.__version__, version)
        self.assertFalse(gr.__version__.startswith('v' + gr.major_version()))
        self.assertTrue(gr.__version__.endswith(gr.version_info.extra))

    def test_011_types(self):
        self.assertIsInstance(gr.version_info, tuple)
        self.assertEqual(len(gr.version_info), 5)
        for number in gr.version_info[:4]:
            self.assertIs(type(number), int)
            self.assertGreaterEqual(number, 0)
        self.assertIs(type(gr.version_info.extra), str)

    def test_012_fields(self):
        info = parse('v3.11.0.2git-1239-g285dec2c', '3', '11', '0')
        self.assertEqual(info._fields, ('major', 'api', 'abi', 'patch', 'extra'))
        self.assertEqual((info.major, info.api, info.abi, info.patch, info.extra),
                         (info[0], info[1], info[2], info[3], info[4]))
        self.assertEqual(info[:2], (3, 11))
        self.assertEqual(info[-1], 'git-1239-g285dec2c')
        major, api, abi, patch, extra = info
        self.assertEqual((major, api, abi, patch), (3, 11, 0, 2))
        self.assertEqual(repr(info),
                         "version_info(major=3, api=11, abi=0, patch=2, extra='git-1239-g285dec2c')")

    def test_013_comparison(self):
        for text in ('3.10.9.2', 'v3.10.9.2-rc1', 'v3.10.9.2git-7-g0123abcd'):
            info = parse(text, '3', '10', '9')
            with self.subTest(version=text):
                self.assertTrue(info >= (3,))
                self.assertTrue(info >= (3, 10))
                self.assertTrue(info > (3, 9, 12))
                self.assertTrue(info >= (3, 10, 9))
                self.assertTrue(info >= (3, 10, 9, 2))
                self.assertTrue(info < (3, 10, 9, 3))
                self.assertTrue(info < (3, 10, 10))
                self.assertTrue(info < (3, 11))
                self.assertTrue(info < (4,))
                self.assertTrue(info != (3, 10))
                self.assertEqual(info[:2], (3, 10))
                self.assertEqual(info[:4], (3, 10, 9, 2))
        self.assertEqual(parse('3.10.9.2', '3', '10', '9'), (3, 10, 9, 2, ''))
        self.assertLess(parse('3.10.9.2', '3', '10', '9'), parse('v3.11.0.0git-1-g0123abcd', '3', '11', '0'))

    def test_014_running_version_comparison(self):
        self.assertTrue(gr.version_info >= (3,))
        self.assertTrue(gr.version_info >= (3, 10))
        self.assertTrue(gr.version_info < (99, 0, 0, 0))
        self.assertEqual(gr.version_info[:2], (int(gr.major_version()), int(gr.api_version())))

    def test_015_existing_functions_unchanged(self):
        for function in (gr.version, gr.major_version, gr.api_version, gr.minor_version):
            self.assertIs(type(function()), str)
        self.assertTrue(gr.major_version().isdigit())
        self.assertTrue(gr.api_version().isdigit())
        self.assertIn(gr.major_version() + '.' + gr.api_version(), gr.version())

    def test_016_namespace(self):
        self.assertEqual(sorted(_version.__all__), ['__version__', 'version_info'])
        for name in ('namedtuple', 're', '_parse_version', '_version_info'):
            self.assertFalse(hasattr(gr, name), name)


if __name__ == '__main__':
    gr_unittest.run(test_version_info)
