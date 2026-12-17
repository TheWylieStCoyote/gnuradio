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
import io
import runpy
import warnings

from gnuradio import gr_unittest
from gnuradio.gr import pubsub as pubsub_module
from gnuradio.gr.pubsub import pubsub


class test_pubsub(gr_unittest.TestCase):

    def setUp(self):
        self.ps = pubsub()
        self.calls = []

    def recorder(self, name):
        def record(value):
            self.calls.append((name, value))
        return record

    # Behaviour that predates the decorator, context manager and repr.

    def test_001_plain_keys(self):
        ps = self.ps
        self.assertIsInstance(ps, dict)
        self.assertEqual(len(ps), 0)
        ps['a'] = 1
        ps['b'] = 'two'
        self.assertEqual(ps['a'], 1)
        self.assertEqual(ps['b'], 'two')
        ps['a'] = 3
        self.assertEqual(ps['a'], 3)
        self.assertEqual(len(ps), 2)
        self.assertEqual(list(ps), ['a', 'b'])
        self.assertEqual(list(ps.keys()), ['a', 'b'])
        self.assertEqual(list(ps.items()), [('a', 3), ('b', 'two')])
        self.assertEqual(ps, {'a': 3, 'b': 'two'})

    def test_002_constructor_takes_no_arguments(self):
        with self.assertRaises(TypeError):
            pubsub({'a': 1})
        with self.assertRaises(TypeError):
            pubsub(a=1)

    def test_003_reading_missing_key_creates_it(self):
        ps = self.ps
        self.assertNotIn('foo', ps)
        self.assertIsNone(ps.get('foo'))
        self.assertNotIn('foo', ps)
        self.assertIsNone(ps['foo'])
        self.assertIn('foo', ps)
        self.assertEqual(len(ps), 1)
        self.assertEqual(ps, {'foo': None})

    def test_004_subscribers_called_in_order_with_value(self):
        ps = self.ps
        self.assertIsNone(ps.subscribe('foo', self.recorder('first')))
        self.assertEqual(ps, {'foo': None})
        self.assertIsNone(ps.subscribe('foo', self.recorder('second')))
        ps.subscribe('other', self.recorder('other'))
        self.assertEqual(self.calls, [])
        ps['foo'] = 'bar'
        self.assertEqual(self.calls, [('first', 'bar'), ('second', 'bar')])
        # Setting the same value again notifies again.
        ps['foo'] = 'bar'
        self.assertEqual(len(self.calls), 4)
        # Reading does not notify.
        self.assertEqual(ps['foo'], 'bar')
        self.assertEqual(len(self.calls), 4)

    def test_005_same_subscriber_twice(self):
        ps = self.ps
        cb = self.recorder('cb')
        ps.subscribe('foo', cb)
        ps.subscribe('foo', cb)
        ps['foo'] = 1
        self.assertEqual(self.calls, [('cb', 1), ('cb', 1)])
        ps.unsubscribe('foo', cb)
        ps['foo'] = 2
        self.assertEqual(self.calls[2:], [('cb', 2)])

    def test_006_subscriber_exception_propagates(self):
        ps = self.ps

        def fail(value):
            raise RuntimeError(value)
        ps.subscribe('foo', fail)
        ps.subscribe('foo', self.recorder('late'))
        with self.assertRaises(RuntimeError):
            ps['foo'] = 5
        # The value was stored before the subscribers ran.
        self.assertEqual(ps['foo'], 5)
        self.assertEqual(self.calls, [])

    def test_007_unsubscribe(self):
        ps = self.ps
        first = self.recorder('first')
        second = self.recorder('second')
        ps.subscribe('foo', first)
        ps.subscribe('foo', second)
        self.assertIsNone(ps.unsubscribe('foo', first))
        ps['foo'] = 1
        self.assertEqual(self.calls, [('second', 1)])
        with self.assertRaises(ValueError):
            ps.unsubscribe('foo', first)
        with self.assertRaises(KeyError):
            ps.unsubscribe('unknown', first)
        self.assertNotIn('unknown', ps)

    def test_008_publisher_result_is_returned_not_stored(self):
        ps = self.ps
        count = []

        def publisher():
            count.append(None)
            return 42 + len(count)
        self.assertIsNone(ps.publish('baz', publisher))
        self.assertEqual(ps, {'baz': None})
        self.assertEqual(count, [])
        self.assertEqual(ps['baz'], 43)
        self.assertEqual(ps['baz'], 44)
        # Only reads through [] call the publisher; the stored value is
        # untouched and is what the other dict methods see.
        self.assertIsNone(ps.get('baz'))
        self.assertEqual(list(ps.values()), [None])
        self.assertEqual(dict(ps), {'baz': None})
        self.assertEqual(len(count), 2)

    def test_009_setting_published_key(self):
        ps = self.ps
        ps.publish('baz', lambda: 42)
        ps.subscribe('baz', self.recorder('sub'))
        ps['baz'] = 'bazzz'
        self.assertEqual(self.calls, [('sub', 'bazzz')])
        self.assertEqual(ps['baz'], 42)
        self.assertEqual(ps.get('baz'), 'bazzz')
        self.assertIsNone(ps.unpublish('baz'))
        self.assertEqual(ps['baz'], 'bazzz')

    def test_010_unpublish(self):
        ps = self.ps
        ps.publish('baz', lambda: 42)
        ps.unpublish('baz')
        self.assertIsNone(ps['baz'])
        # Without a publisher it is a no-op, on an unknown key an error.
        ps.unpublish('baz')
        with self.assertRaises(KeyError):
            ps.unpublish('unknown')
        self.assertNotIn('unknown', ps)
        # Publishing None is the same as unpublishing.
        ps.publish('baz', lambda: 42)
        self.assertIsNone(ps.publish('baz', None))
        self.assertIsNone(ps['baz'])

    def test_011_proxy_read_and_write(self):
        ps = self.ps
        other = pubsub()
        other['foo'] = 1
        self.assertIsNone(ps.proxy('foo', other))
        self.assertEqual(ps['foo'], 1)
        # Target to proxy.
        other['foo'] = 2
        self.assertEqual(ps['foo'], 2)
        # Proxy to target; nothing is stored locally.
        ps['foo'] = 3
        self.assertEqual(other['foo'], 3)
        self.assertIsNone(ps.get('foo'))
        self.assertEqual(ps, {'foo': None})
        # A publisher on the target is seen through the proxy.
        other.publish('foo', lambda: 'published')
        self.assertEqual(ps['foo'], 'published')

    def test_012_proxy_newkey_and_missing_target_key(self):
        ps = self.ps
        other = pubsub()
        ps.proxy('local', other, 'remote')
        self.assertNotIn('remote', other)
        self.assertIsNone(ps['local'])
        self.assertIn('remote', other)
        ps['local'] = 7
        self.assertEqual(other, {'remote': 7})
        self.assertNotIn('local', other)
        self.assertNotIn('remote', ps)

    def test_013_proxy_forwards_subscribe_and_publish(self):
        ps = self.ps
        other = pubsub()
        local = self.recorder('local')
        ps.subscribe('foo', local)
        ps.proxy('foo', other, 'bar')
        forwarded = self.recorder('forwarded')
        ps.subscribe('foo', forwarded)
        # Local subscribers hear writes through the proxy, not writes made
        # directly to the target.
        other['bar'] = 1
        self.assertEqual(self.calls, [('forwarded', 1)])
        del self.calls[:]
        ps['foo'] = 2
        self.assertEqual(self.calls, [('forwarded', 2), ('local', 2)])
        del self.calls[:]
        ps.unsubscribe('foo', forwarded)
        with self.assertRaises(ValueError):
            ps.unsubscribe('foo', local)
        other['bar'] = 3
        self.assertEqual(self.calls, [])
        ps.publish('foo', lambda: 'pub')
        self.assertEqual(other['bar'], 'pub')
        ps.unpublish('foo')
        self.assertEqual(other['bar'], 3)

    def test_014_unproxy(self):
        ps = self.ps
        other = pubsub()
        ps['foo'] = 'local'
        ps.proxy('foo', other)
        ps['foo'] = 'remote'
        self.assertEqual(ps['foo'], 'remote')
        self.assertIsNone(ps.unproxy('foo'))
        self.assertEqual(ps['foo'], 'local')
        self.assertEqual(other['foo'], 'remote')
        # Without a proxy it is a no-op. Unlike unpublish and unsubscribe
        # it does not raise for an unknown key, and does not create it.
        ps.unproxy('foo')
        self.assertIsNone(ps.unproxy('unknown'))
        self.assertNotIn('unknown', ps)
        self.assertIsNone(ps['unknown'])

    def test_015_main_script(self):
        out = io.StringIO()
        with warnings.catch_warnings():
            # runpy warns that the module is already imported.
            warnings.simplefilter('ignore', RuntimeWarning)
            with contextlib.redirect_stdout(out):
                runpy.run_module('gnuradio.gr.pubsub', run_name='__main__')
        self.assertEqual(out.getvalue().splitlines(), [
            "Auto-created key 'foo' value: None",
            "Updating 'foo' with three subscribers:",
            "len=3",
            "param 'bar'",
            "val='bar'",
            "Updating 'foo' after removing a subscriber:",
            "param 'bar2'",
            "val='bar2'",
            "Published value of 'baz': 42",
            "Value of 'baz' with no publisher: None",
            "Cached value of 'baz' after being set: bazzz",
        ])

    # Decorator forms, subscribed() and repr.

    def test_016_subscribe_as_decorator(self):
        ps = self.ps
        decorator = ps.subscribe('freq')
        self.assertNotIn('freq', ps)

        def on_freq(value):
            self.calls.append(('on_freq', value))
        self.assertIs(decorator(on_freq), on_freq)
        ps['freq'] = 100
        self.assertEqual(self.calls, [('on_freq', 100)])

        @ps.subscribe('freq')
        def second(value):
            self.calls.append(('second', value))
        ps['freq'] = 200
        self.assertEqual(self.calls[1:], [('on_freq', 200), ('second', 200)])
        ps.unsubscribe('freq', on_freq)
        ps.unsubscribe('freq', second)
        self.assertEqual(second.__name__, 'second')

    def test_017_none_is_not_an_omitted_argument(self):
        # Both calls were accepted before the decorator forms existed.
        ps = self.ps
        self.assertIsNone(ps.subscribe('foo', None))
        with self.assertRaises(TypeError):
            ps['foo'] = 1
        ps.publish('baz', lambda: 42)
        self.assertIsNone(ps.publish('baz', None))
        self.assertIsNone(ps['baz'])

    def test_018_publish_as_decorator(self):
        ps = self.ps

        @ps.publish('time')
        def now():
            return 12.5
        self.assertEqual(now(), 12.5)
        self.assertEqual(ps['time'], 12.5)
        self.assertIsNone(ps.get('time'))
        ps.unpublish('time')
        self.assertIsNone(ps['time'])
        # Through a proxy the function is published on the target.
        other = pubsub()
        ps.proxy('time', other, 'clock')
        self.assertIs(ps.publish('time')(now), now)
        self.assertEqual(other['clock'], 12.5)

    def test_019_subscribed(self):
        ps = self.ps
        cb = self.recorder('cb')
        manager = ps.subscribed('freq', cb)
        # Nothing happens before the with block is entered.
        self.assertNotIn('freq', ps)
        ps['freq'] = 1
        with manager:
            ps['freq'] = 2
        ps['freq'] = 3
        self.assertEqual(self.calls, [('cb', 2)])
        with self.assertRaises(ValueError):
            ps.unsubscribe('freq', cb)

    def test_020_subscribed_unsubscribes_on_exception(self):
        ps = self.ps
        cb = self.recorder('cb')
        with self.assertRaises(RuntimeError):
            with ps.subscribed('freq', cb):
                ps['freq'] = 1
                raise RuntimeError('body failed')
        ps['freq'] = 2
        self.assertEqual(self.calls, [('cb', 1)])

    def test_021_subscribed_tolerates_removal_in_body(self):
        ps = self.ps
        cb = self.recorder('cb')
        other = self.recorder('other')
        ps.subscribe('freq', other)
        with ps.subscribed('freq', cb):
            ps.unsubscribe('freq', cb)
        with ps.subscribed('freq', cb):
            del ps['freq']
        ps['freq'] = 1
        self.assertEqual(self.calls, [])
        # An exception from the body is not replaced by one from the exit.
        with self.assertRaises(RuntimeError):
            with ps.subscribed('freq', cb):
                ps.unsubscribe('freq', cb)
                raise RuntimeError('body failed')

    def test_022_subscribed_enter_returns_subscriber(self):
        ps = self.ps
        cb = self.recorder('cb')
        with ps.subscribed('freq', cb) as entered:
            self.assertIs(entered, cb)
        with ps.subscribed('freq', lambda value: self.calls.append(value)) as entered:
            ps['freq'] = 1
        self.assertEqual(self.calls, [1])
        ps.subscribe('freq', entered)
        ps['freq'] = 2
        self.assertEqual(self.calls, [1, 2])

    def test_023_subscribed_through_proxy(self):
        ps = self.ps
        other = pubsub()
        ps.proxy('freq', other, 'rf_freq')
        with ps.subscribed('freq', self.recorder('cb')):
            other['rf_freq'] = 1
            ps['freq'] = 2
        other['rf_freq'] = 3
        self.assertEqual(self.calls, [('cb', 1), ('cb', 2)])

    def test_024_repr(self):
        ps = self.ps
        self.assertEqual(repr(ps), '<pubsub {}>')
        ps['freq'] = 100.0
        ps['name'] = 'x'
        self.assertEqual(repr(ps), "<pubsub {'freq': 100.0, 'name': 'x'}>")
        ps.subscribe('freq', self.recorder('a'))
        self.assertEqual(repr(ps), "<pubsub {'freq': 100.0 (1 subscriber), 'name': 'x'}>")
        ps.subscribe('freq', self.recorder('b'))
        ps.publish('time', lambda: 12.5)
        ps.proxy('gain', pubsub(), 'rf_gain')
        ps.publish('freq', lambda: 1.0)
        self.assertEqual(
            repr(ps),
            "<pubsub {'freq': 100.0 (publisher, 2 subscribers), 'name': 'x', "
            "'time': None (publisher), 'gain': None (proxy -> 'rf_gain')}>")
        # str() follows repr(), as it does for a dict.
        self.assertEqual(str(ps), repr(ps))
        ps.unpublish('freq')
        ps.unpublish('time')
        ps.unproxy('gain')
        self.assertEqual(
            repr(ps),
            "<pubsub {'freq': 100.0 (2 subscribers), 'name': 'x', 'time': None, 'gain': None}>")

    def test_025_repr_has_no_side_effects(self):
        ps = self.ps
        other = pubsub()

        def publisher():
            self.calls.append('publisher called')
            return 1
        ps.publish('time', publisher)
        other.publish('remote', publisher)
        ps.proxy('local', other, 'remote')
        ps.proxy('unset', other, 'missing')
        ps.subscribe('freq', self.recorder('sub'))
        before = (dict(ps), dict(other))
        repr(ps)
        repr(other)
        str(ps)
        self.assertEqual(self.calls, [])
        self.assertEqual((dict(ps), dict(other)), before)
        self.assertNotIn('missing', other)

    def test_026_repr_of_subclass_and_of_itself(self):
        class siggen(pubsub):
            pass
        ps = siggen()
        ps['a'] = 1
        self.assertEqual(repr(ps), "<siggen {'a': 1}>")
        ps['self'] = ps
        self.assertEqual(repr(ps), "<siggen {'a': 1, 'self': <pubsub ...>}>")
        # Keys that got in behind the back of __setitem__ are shown as well.
        ps = pubsub()
        ps.update(a=1)
        self.assertEqual(repr(ps), "<pubsub {'a': 1}>")

    def test_027_public_names(self):
        public = [name for name in dir(pubsub_module) if not name.startswith('_')]
        self.assertEqual(public, ['pubsub'])
        added = sorted(name for name in set(dir(pubsub)) - set(dir(dict))
                       if not name.startswith('_'))
        self.assertEqual(added, ['proxy', 'publish', 'subscribe', 'subscribed',
                                 'unproxy', 'unpublish', 'unsubscribe'])


if __name__ == '__main__':
    gr_unittest.run(test_pubsub)
