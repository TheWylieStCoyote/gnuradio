#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" PMTs as JSON: p.to_json() and pmt.from_json() """

import json
import math
import unittest
from ctypes import sizeof, c_long

import numpy as np
import pmt

LONG_MAX = (1 << (8 * sizeof(c_long) - 1)) - 1
LONG_MIN = -LONG_MAX - 1


def samples():
    """ PMTs of every kind """
    nan, inf = float('nan'), float('inf')
    a = pmt.intern('a')
    yield from (
        pmt.PMT_NIL, pmt.PMT_T, pmt.PMT_F, pmt.PMT_EOF,
        a, pmt.intern(''), pmt.intern('ä € "quoted" \\ \n'), pmt.intern('__pmt__'),
        pmt.from_long(0), pmt.from_long(-7), pmt.from_long(LONG_MAX), pmt.from_long(LONG_MIN),
        pmt.from_uint64(0), pmt.from_uint64(7), pmt.from_uint64(2**64 - 1),
        pmt.from_double(0.0), pmt.from_double(-0.0), pmt.from_double(1.0), pmt.from_double(2.5e-300),
        pmt.from_double(inf), pmt.from_double(-inf),
        pmt.from_complex(1, -2), pmt.from_complex(inf, 0),
        pmt.to_pmt([]), pmt.to_pmt([1, 'a', 2.5, None, True, [1, [2]]]),
        pmt.make_tuple(), pmt.to_pmt((1,)), pmt.to_pmt((1, 'a', (2, 3))),
        pmt.make_tuple(*[pmt.from_long(i) for i in range(10)]),
        pmt.cons(a, pmt.from_long(1)), pmt.cons(pmt.PMT_NIL, pmt.PMT_T),
        pmt.cons(a, pmt.cons(a, a)),
        pmt.make_list(1), pmt.make_list(1, 'a', 2.5), pmt.make_list(pmt.PMT_NIL, pmt.PMT_NIL),
        pmt.make_list(pmt.cons(a, a)), pmt.make_list(pmt.make_list(1), pmt.make_list()),
        pmt.make_dict(a=1), pmt.make_dict(freq=915e6, gains=[10, 2.5], name='rx', sub={'x': (1, 2)}),
        pmt.make_dict({1: 'one', 2.5: 'x', pmt.PMT_T: 'y'}), pmt.make_dict({'__pmt__': 'tuple', 'value': 1}),
        pmt.make_dict({(1, 2): 'tuple key'}), pmt.make_dict({'a': 1, 2: 2}),
        # a dict that has a key twice
        pmt.acons(a, pmt.from_long(1), pmt.acons(a, pmt.from_long(2), pmt.PMT_NIL)),
        pmt.make_pdu({'seq': 1}, b'ab'), pmt.make_pdu(data=np.zeros(0, dtype=np.complex64)),
        pmt.to_pmt({'rx_time': (pmt.from_uint64(1700000000), 0.25), 'z': 1 + 2j}),
    )
    for tag in ('u8', 's8', 'u16', 's16', 'u32', 's32', 'u64', 's64'):
        yield getattr(pmt, 'init_%svector' % tag)(0, [])
        yield getattr(pmt, 'init_%svector' % tag)(3, [0, 1, 100])
    yield pmt.init_s8vector(2, [-128, 127])
    yield pmt.init_u64vector(1, [2**64 - 1])
    yield pmt.init_s64vector(2, [-2**63, 2**63 - 1])
    for tag in ('f32', 'f64'):
        yield getattr(pmt, 'init_%svector' % tag)(0, [])
        yield getattr(pmt, 'init_%svector' % tag)(4, [0.5, -1.25, 1e30, 1 / 3])
        yield getattr(pmt, 'init_%svector' % tag)(2, [inf, -inf])
    for tag in ('c32', 'c64'):
        yield getattr(pmt, 'init_%svector' % tag)(0, [])
        yield getattr(pmt, 'init_%svector' % tag)(2, [1 + 2j, complex(inf, -0.5)])


def strict_loads(text):
    """ json.loads() that takes nothing but JSON """
    def reject(token):
        raise ValueError("not JSON: %s" % token)
    return json.loads(text, parse_constant=reject)


class test_typed_json(unittest.TestCase):

    def test_round_trip(self):
        for p in samples():
            with self.subTest(p=p.to_repr()):
                text = p.to_json(typed=True)
                self.assertIsInstance(text, str)
                strict_loads(text)
                back = pmt.from_json(text)
                self.assertTrue(pmt.equal(back, p), "%s != %s" % (back.to_repr(), p.to_repr()))
                self.assertEqual(back.type_name(), p.type_name())
                self.assertEqual(back.to_repr(), p.to_repr())
                self.assertEqual(back.to_json(typed=True), text)

    def test_round_trip_nan(self):
        # NaN is equal to nothing, itself included
        for p in (pmt.from_double(float('nan')), pmt.from_complex(float('nan'), 1),
                  pmt.init_f32vector(2, [float('nan'), 1]), pmt.init_c64vector(1, [complex(0, float('nan'))])):
            text = p.to_json(typed=True)
            strict_loads(text)
            back = pmt.from_json(text)
            self.assertEqual(back.type_name(), p.type_name())
            self.assertEqual(back.to_json(typed=True), text)
        self.assertTrue(math.isnan(pmt.to_double(pmt.from_json(pmt.from_double(float('nan')).to_json(typed=True)))))
        self.assertEqual(pmt.from_double(float('nan')).to_json(typed=True), '{"__pmt__": "real", "value": "nan"}')

    def test_identical_objects(self):
        for p in (pmt.PMT_NIL, pmt.PMT_T, pmt.PMT_F, pmt.PMT_EOF, pmt.intern('a')):
            self.assertIs(pmt.from_json(p.to_json(typed=True)), p)

    def test_format(self):
        def typed(p):
            return json.loads(p.to_json(typed=True))
        # what JSON has is not wrapped
        self.assertEqual(pmt.to_pmt({'a': [1, 2.5, 'b', True, None]}).to_json(typed=True),
                         '{"a": [1, 2.5, "b", true, null]}')
        self.assertEqual(typed(pmt.from_uint64(7)), {'__pmt__': 'uint64', 'value': 7})
        self.assertEqual(typed(pmt.from_complex(1, 2)), {'__pmt__': 'complex', 'value': [1.0, 2.0]})
        self.assertEqual(typed(pmt.from_double(float('-inf'))), {'__pmt__': 'real', 'value': '-inf'})
        self.assertEqual(typed(pmt.to_pmt((1, 'a'))), {'__pmt__': 'tuple', 'value': [1, 'a']})
        self.assertEqual(typed(pmt.make_list(1, 'a')), {'__pmt__': 'list', 'value': [1, 'a']})
        self.assertEqual(typed(pmt.cons('a', 1)), {'__pmt__': 'pair', 'value': ['a', 1]})
        self.assertEqual(typed(pmt.PMT_EOF), {'__pmt__': 'eof'})
        self.assertEqual(typed(pmt.init_s16vector(2, [-1, 1])), {'__pmt__': 's16vector', 'value': [-1, 1]})
        self.assertEqual(typed(pmt.init_c32vector(1, [1 + 2j])), {'__pmt__': 'c32vector', 'value': [[1.0, 2.0]]})
        self.assertEqual(typed(pmt.init_f64vector(2, [0.5, float('inf')])),
                         {'__pmt__': 'f64vector', 'value': [0.5, 'inf']})
        self.assertEqual(typed(pmt.make_dict({1: 'one'})), {'__pmt__': 'dict', 'value': [[1, 'one']]})
        self.assertEqual(typed(pmt.make_dict({'__pmt__': 1})), {'__pmt__': 'dict', 'value': [['__pmt__', 1]]})
        self.assertEqual(typed(pmt.make_pdu({'seq': 1}, b'ab')),
                         {'__pmt__': 'pair', 'value': [{'seq': 1}, {'__pmt__': 'u8vector', 'value': [97, 98]}]})

    def test_dict_order_is_kept(self):
        d = pmt.make_dict()
        for key in 'cabd':
            d = pmt.dict_add(d, key, key.upper())
        text = d.to_json(typed=True)
        self.assertEqual(text, '{"d": "D", "b": "B", "a": "A", "c": "C"}')
        self.assertEqual([k.to_python() for k in pmt.from_json(text)], ['d', 'b', 'a', 'c'])

    def test_long_list(self):
        lst = pmt.make_list(*range(20000))
        back = pmt.from_json(lst.to_json(typed=True))
        self.assertTrue(pmt.equal(back, lst))
        self.assertEqual(json.loads(lst.to_json()), list(range(20000)))

    def test_malformed(self):
        for text in ('{"__pmt__": "nosuchtype", "value": 1}',
                     '{"__pmt__": 7, "value": 1}',
                     '{"__pmt__": "tuple"}',
                     '{"__pmt__": "tuple", "value": 1}',
                     '{"__pmt__": "tuple", "value": [], "more": 1}',
                     '{"__pmt__": "eof", "value": 1}',
                     '{"__pmt__": "uint64", "value": -1}',
                     '{"__pmt__": "uint64", "value": 18446744073709551616}',
                     '{"__pmt__": "uint64", "value": 1.5}',
                     '{"__pmt__": "uint64", "value": true}',
                     '{"__pmt__": "real", "value": "big"}',
                     '{"__pmt__": "real", "value": null}',
                     '{"__pmt__": "complex", "value": 1}',
                     '{"__pmt__": "complex", "value": [1]}',
                     '{"__pmt__": "complex", "value": [1, "x"]}',
                     '{"__pmt__": "pair", "value": [1]}',
                     '{"__pmt__": "pair", "value": [1, 2, 3]}',
                     '{"__pmt__": "dict", "value": {"a": 1}}',
                     '{"__pmt__": "dict", "value": [["a"]]}',
                     '{"__pmt__": "dict", "value": ["ab"]}',
                     '{"__pmt__": "u8vector", "value": "abc"}',
                     '{"__pmt__": "u8vector", "value": [1.5]}',
                     '{"__pmt__": "u8vector", "value": [256]}',
                     '{"__pmt__": "u8vector", "value": [-1]}',
                     '{"__pmt__": "s8vector", "value": [128]}',
                     '{"__pmt__": "u64vector", "value": [18446744073709551616]}',
                     '{"__pmt__": "f32vector", "value": ["a"]}',
                     '{"__pmt__": "c32vector", "value": [1]}',
                     '{"__pmt__": "x8vector", "value": []}',
                     '{"__pmt__": "vector", "value": []}',
                     '[{"__pmt__": "tuple", "value": [{"__pmt__": "nope", "value": 1}]}]'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "malformed typed PMT"):
                    pmt.from_json(text)

        with self.assertRaisesRegex(ValueError, "unknown type 'nosuchtype'"):
            pmt.from_json('{"__pmt__": "nosuchtype"}')

    def test_numbers_in_typed_values(self):
        # an integer is fine where a float is expected
        self.assertEqual(pmt.from_json('{"__pmt__": "f32vector", "value": [1, 2]}').type_name(), 'f32vector')
        self.assertEqual(pmt.to_complex(pmt.from_json('{"__pmt__": "complex", "value": [1, 2]}')), 1 + 2j)
        self.assertEqual(pmt.to_double(pmt.from_json('{"__pmt__": "real", "value": 3}')), 3.0)
        # more than the ten elements make_tuple() of the C++ library takes
        t = pmt.from_json('{"__pmt__": "tuple", "value": %s}' % json.dumps(list(range(25))))
        self.assertTrue(pmt.is_tuple(t))
        self.assertEqual(t.to_python(), tuple(range(25)))


class test_plain_json(unittest.TestCase):

    def plain(self, p, **kwargs):
        return json.loads(p.to_json(**kwargs))

    def test_scalars(self):
        self.assertEqual(pmt.PMT_NIL.to_json(), 'null')
        self.assertEqual(pmt.PMT_T.to_json(), 'true')
        self.assertEqual(pmt.PMT_F.to_json(), 'false')
        self.assertEqual(pmt.intern('a "b"').to_json(), '"a \\"b\\""')
        self.assertEqual(pmt.from_long(-7).to_json(), '-7')
        self.assertEqual(pmt.from_uint64(2**64 - 1).to_json(), '18446744073709551615')
        self.assertEqual(pmt.from_double(2.5).to_json(), '2.5')
        self.assertEqual(pmt.from_double(1.0).to_json(), '1.0')
        self.assertEqual(pmt.from_complex(1, -2).to_json(), '[1.0, -2.0]')

    def test_containers(self):
        self.assertEqual(self.plain(pmt.to_pmt([1, 'a', [2.5, None]])), [1, 'a', [2.5, None]])
        self.assertEqual(self.plain(pmt.to_pmt((1, 'a', (2,)))), [1, 'a', [2]])
        self.assertEqual(self.plain(pmt.make_tuple()), [])
        self.assertEqual(self.plain(pmt.make_list(1, 'a')), [1, 'a'])
        self.assertEqual(self.plain(pmt.cons('a', 1)), ['a', 1])
        self.assertEqual(self.plain(pmt.cons('a', pmt.cons('b', 'c'))), ['a', 'b', 'c'])
        self.assertEqual(self.plain(pmt.make_dict(freq=915e6, sub={'x': (1, 2)})),
                         {'freq': 915e6, 'sub': {'x': [1, 2]}})
        self.assertEqual(self.plain(pmt.make_pdu({'seq': 1}, b'ab')), [{'seq': 1}, [97, 98]])

    def test_uniform_vectors(self):
        self.assertEqual(pmt.init_u8vector(3, [1, 2, 3]).to_json(), '[1, 2, 3]')
        self.assertEqual(pmt.init_s64vector(1, [-2**63]).to_json(), '[-9223372036854775808]')
        self.assertEqual(pmt.init_f32vector(2, [0.5, -1.25]).to_json(), '[0.5, -1.25]')
        self.assertEqual(pmt.init_c64vector(2, [1 + 2j, 3]).to_json(), '[[1.0, 2.0], [3.0, 0.0]]')
        self.assertEqual(pmt.init_c32vector(0, []).to_json(), '[]')

    def test_dict_keys(self):
        # (True is the same key as 1 in a Python dict)
        d = pmt.make_dict({1: 'a', 2.5: 'b', pmt.PMT_T: 'c', pmt.PMT_NIL: 'd', pmt.from_uint64(7): 'e'})
        self.assertEqual(self.plain(d), {'1': 'a', '2.5': 'b', 'true': 'c', 'null': 'd', '7': 'e'})
        # as json.dumps() writes them
        self.assertEqual(self.plain(d.without(1)), json.loads(json.dumps({2.5: 'b', True: 'c', None: 'd', 7: 'e'})))
        for key in ((1, 2), [1], 1j, np.zeros(1, dtype=np.uint8)):
            with self.assertRaisesRegex(TypeError, "typed=True"):
                pmt.make_dict({pmt.to_pmt(key): 1}).to_json()

    def test_keyword_arguments(self):
        d = pmt.make_dict(b=1, a=[1, 2])
        self.assertEqual(d.to_json(sort_keys=True), '{"a": [1, 2], "b": 1}')
        self.assertEqual(d.to_json(sort_keys=True, separators=(',', ':')), '{"a":[1,2],"b":1}')
        self.assertEqual(d.to_json(indent=1, sort_keys=True), '{\n "a": [\n  1,\n  2\n ],\n "b": 1\n}')
        self.assertEqual(pmt.intern('ä').to_json(), '"\\u00e4"')
        self.assertEqual(pmt.intern('ä').to_json(ensure_ascii=False), '"ä"')
        self.assertEqual(d.to_json(True, sort_keys=True), '{"a": [1, 2], "b": 1}')

    def test_not_finite(self):
        self.assertEqual(pmt.from_double(float('inf')).to_json(), 'Infinity')
        self.assertEqual(pmt.from_double(float('nan')).to_json(), 'NaN')
        self.assertEqual(pmt.init_f32vector(1, [float('-inf')]).to_json(), '[-Infinity]')
        with self.assertRaises(ValueError):
            pmt.from_double(float('inf')).to_json(allow_nan=False)
        with self.assertRaises(ValueError):
            pmt.from_complex(0, float('nan')).to_json(allow_nan=False)
        # read back by from_json(), as by json.loads()
        self.assertEqual(pmt.to_double(pmt.from_json('-Infinity')), float('-inf'))
        self.assertTrue(math.isnan(pmt.to_double(pmt.from_json('NaN'))))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "typed=True"):
            pmt.PMT_EOF.to_json()
        with self.assertRaises(ValueError):
            pmt.to_pmt([pmt.PMT_EOF]).to_json()
        bad = pmt.string_to_symbol(b'\xff\xfe')
        for typed in (False, True):
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                bad.to_json(typed=typed)
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                pmt.dict_add(pmt.make_dict(), bad, pmt.PMT_T).to_json(typed=typed)

    def test_same_as_json_of_to_python(self):
        # where to_python() gives something json.dumps() takes
        for value in ({'freq': 915e6, 'gains': [10, 2.5], 'name': 'rx', 'on': True, 'sub': {'n': None}},
                      [1, [2, [3, 'a']]], 'text', 7, 2.5, True, None, (1, (2, 'a'))):
            p = pmt.to_pmt(value)
            self.assertEqual(json.loads(p.to_json()), json.loads(json.dumps(pmt.to_python(p))))

    def test_what_plain_loses(self):
        def there_and_back(p):
            return pmt.from_json(p.to_json())
        self.assertEqual(there_and_back(pmt.to_pmt((1, 2))).type_name(), 'vector')
        self.assertEqual(there_and_back(pmt.make_list(1, 2)).type_name(), 'vector')
        self.assertEqual(there_and_back(pmt.init_u8vector(1, [1])).type_name(), 'vector')
        self.assertEqual(there_and_back(pmt.from_uint64(7)).type_name(), 'integer')
        self.assertEqual(there_and_back(pmt.from_uint64(2**64 - 1)).type_name(), 'uint64')
        self.assertEqual(there_and_back(pmt.from_complex(1, 2)).type_name(), 'vector')
        # what JSON has comes back as it was
        for value in ({'freq': 915e6, 'gains': [10, 2.5], 'name': 'rx', 'on': True, 'n': None, 'd': {'x': 1}},
                      [], [[]], 'a', 1, 1.0, -0.0, False, None):
            p = pmt.to_pmt(value)
            back = there_and_back(p)
            self.assertTrue(pmt.equal(back, p))
            self.assertEqual(back.to_repr(), p.to_repr())


class test_from_json(unittest.TestCase):

    def test_values(self):
        self.assertIs(pmt.from_json('null'), pmt.PMT_NIL)
        self.assertIs(pmt.from_json('true'), pmt.PMT_T)
        self.assertIs(pmt.from_json('false'), pmt.PMT_F)
        self.assertIs(pmt.from_json('"a"'), pmt.intern('a'))
        self.assertEqual(pmt.from_json('7').to_repr(), 'pmt.from_long(7)')
        self.assertEqual(pmt.from_json('-7').to_repr(), 'pmt.from_long(-7)')
        self.assertEqual(pmt.from_json('7.0').to_repr(), 'pmt.from_double(7.0)')
        self.assertEqual(pmt.from_json('7e0').to_repr(), 'pmt.from_double(7.0)')
        self.assertEqual(pmt.from_json('"7"').to_repr(), "pmt.intern('7')")
        self.assertEqual(pmt.from_json('"\\u00e4"').to_python(), 'ä')
        self.assertEqual(pmt.from_json('[]').type_name(), 'vector')
        self.assertEqual(len(pmt.from_json('[]')), 0)
        self.assertIs(pmt.from_json('{}'), pmt.PMT_NIL)
        self.assertEqual(pmt.from_json(' [1, [2.5, "a"], {"k": null}] ').to_python(), [1, [2.5, 'a'], {'k': None}])

    def test_integers(self):
        self.assertEqual(pmt.from_json(str(LONG_MAX)).type_name(), 'integer')
        self.assertEqual(pmt.from_json(str(LONG_MIN)).type_name(), 'integer')
        self.assertEqual(pmt.from_json(str(LONG_MAX + 1)).type_name(), 'uint64')
        self.assertEqual(pmt.to_uint64(pmt.from_json('18446744073709551615')), 2**64 - 1)
        for text in ('18446744073709551616', str(LONG_MIN - 1), '[1, {"a": 99999999999999999999999}]'):
            with self.assertRaisesRegex(ValueError, "out of range"):
                pmt.from_json(text)

    def test_objects(self):
        d = pmt.from_json('{"b": 1, "a": {"c": [true]}}')
        self.assertTrue(pmt.is_dict(d))
        self.assertEqual(d.to_python(), {'b': 1, 'a': {'c': [True]}})
        self.assertEqual([k.to_python() for k in d], ['b', 'a'])
        self.assertTrue(all(pmt.is_symbol(k) for k in d))
        # usable as any dict is
        self.assertEqual(d.set('x', 1).without('b').to_python(), {'a': {'c': [True]}, 'x': 1})
        # the last one of a key that is there more than once, as for json.loads()
        self.assertEqual(pmt.from_json('{"a": 1, "a": 2}').to_python(), {'a': 2})

    def test_input_types(self):
        self.assertEqual(pmt.from_json(b'{"a": "\xc3\xa4"}').to_python(), {'a': 'ä'})
        self.assertEqual(pmt.from_json(bytearray(b'[1]')).to_python(), [1])
        for text in (None, 1, [1], {'a': 1}, pmt.intern('1')):
            with self.assertRaises(TypeError):
                pmt.from_json(text)

    def test_not_json(self):
        for text in ('', '{', '[1,]', "{'a': 1}", 'nil', '1 2', b'\xff'):
            with self.assertRaises(ValueError):
                pmt.from_json(text)
        with self.assertRaises(json.JSONDecodeError):
            pmt.from_json('{')

    def test_to_json_needs_a_pmt(self):
        from pmt import pmt_json
        with self.assertRaises(TypeError):
            pmt_json.to_json({'a': 1})
        self.assertEqual(pmt_json.to_json(pmt.from_long(1)), '1')

    def test_messages_from_elsewhere(self):
        # JSON as another program writes it, used as a message
        msg = pmt.from_json('{"freq": 433920000, "gain": 12.5, "antenna": "RX2", "agc": false}')
        self.assertEqual(pmt.to_long(msg['freq']), 433920000)
        self.assertEqual(float(msg['gain']), 12.5)
        self.assertIs(msg['antenna'], pmt.intern('RX2'))
        self.assertTrue(pmt.is_false(msg['agc']))
        self.assertTrue(pmt.equal(pmt.from_bytes(msg.to_bytes()), msg))


if __name__ == '__main__':
    unittest.main()
