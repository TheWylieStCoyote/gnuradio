#!/usr/bin/env python
#
# Copyright 2008,2009 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Abstract GNU Radio publisher/subscriber interface

This is a proof of concept implementation, will likely change significantly.
"""

from reprlib import recursive_repr as _recursive_repr

# Marks an omitted argument where None already has a meaning.
_OMITTED = object()


class _subscription(object):
    """Context manager returned by pubsub.subscribed()."""

    def __init__(self, ps, key, subscriber):
        self._ps = ps
        self._key = key
        self._subscriber = subscriber

    def __enter__(self):
        self._ps.subscribe(self._key, self._subscriber)
        return self._subscriber

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._ps.unsubscribe(self._key, self._subscriber)
        except (KeyError, ValueError):
            # Already removed inside the with block.
            pass
        return False


class pubsub(dict):
    """
    A dict whose keys can have subscribers, a publisher or a proxy.

    This is a proof of concept implementation, will likely change
    significantly.

    Subscribers of a key are called, in the order they subscribed, with the
    new value whenever the key is set. A publisher is called without
    arguments whenever the key is read with ps[key], and its result is
    returned instead of the stored value. A proxied key is read from and
    written to a key of another pubsub. Reading a missing key with ps[key]
    creates it with the value None.

        ps = pubsub()
        ps.subscribe('freq', tune)          # tune(100e6) on ps['freq'] = 100e6
        ps.publish('time', time.time)       # ps['time'] returns time.time()
        ps.proxy('gain', other, 'rf_gain')  # ps['gain'] is other['rf_gain']

        @ps.subscribe('freq')               # the same, as decorators
        def on_freq(value):
            ...

        @ps.publish('time')
        def now():
            ...

        with ps.subscribed('freq', callback):
            ps['freq'] = 101e6              # calls callback(101e6)
        # callback is unsubscribed again here

    Only item access is aware of publishers and proxies: get(), items(),
    values() and comparison see the stored values, and update() and
    setdefault() bypass the subscribers.

    There is no locking: subscribers and publishers run in the thread of
    whoever sets or reads the key, and a pubsub must not be modified from
    several threads at once.
    """

    def __init__(self):
        self._publishers = {}
        self._subscribers = {}
        self._proxies = {}

    def __missing__(self, key, value=None):
        """Create key with the given value and no publisher, subscribers or proxy."""
        dict.__setitem__(self, key, value)
        self._publishers[key] = None
        self._subscribers[key] = []
        self._proxies[key] = None

    def __setitem__(self, key, val):
        """Store val (or pass it to the proxy), then call the subscribers of key with it."""
        if key not in self:
            self.__missing__(key, val)
        elif self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p[newkey] = val
        else:
            dict.__setitem__(self, key, val)
        for sub in self._subscribers[key]:
            # Note this means subscribers will get called in the thread
            # context of the 'set' caller.
            sub(val)

    def __getitem__(self, key):
        """Return the proxied value, the publisher's result or the stored value; creates a missing key."""
        if key not in self:
            self.__missing__(key)
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            return p[newkey]
        elif self._publishers[key] is not None:
            return self._publishers[key]()
        else:
            return dict.__getitem__(self, key)

    @_recursive_repr('<pubsub ...>')
    def __repr__(self):
        """Show the stored values and what is attached to each key, without calling publishers."""
        publishers = getattr(self, '_publishers', {})
        subscribers = getattr(self, '_subscribers', {})
        proxies = getattr(self, '_proxies', {})
        items = []
        for key, value in dict.items(self):
            notes = []
            if proxies.get(key) is not None:
                notes.append('proxy -> %r' % (proxies[key][1],))
            if publishers.get(key) is not None:
                notes.append('publisher')
            count = len(subscribers.get(key, ()))
            if count:
                notes.append('%d subscriber%s' % (count, '' if count == 1 else 's'))
            item = '%r: %r' % (key, value)
            if notes:
                item += ' (%s)' % ', '.join(notes)
            items.append(item)
        return '<%s {%s}>' % (type(self).__name__, ', '.join(items))

    def publish(self, key, publisher=_OMITTED):
        """Make reads of key return publisher(); without publisher, return a decorator doing that."""
        if publisher is _OMITTED:
            def decorator(function):
                self.publish(key, function)
                return function
            return decorator
        if key not in self:
            self.__missing__(key)
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.publish(newkey, publisher)
        else:
            self._publishers[key] = publisher

    def subscribe(self, key, subscriber=_OMITTED):
        """Call subscriber(value) whenever key is set; without subscriber, return a decorator doing that."""
        if subscriber is _OMITTED:
            def decorator(function):
                self.subscribe(key, function)
                return function
            return decorator
        if key not in self:
            self.__missing__(key)
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.subscribe(newkey, subscriber)
        else:
            self._subscribers[key].append(subscriber)

    def subscribed(self, key, subscriber):
        """Return a context manager that keeps subscriber subscribed to key inside a with block."""
        return _subscription(self, key, subscriber)

    def unpublish(self, key):
        """Remove the publisher of key; raises KeyError for an unknown key."""
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.unpublish(newkey)
        else:
            self._publishers[key] = None

    def unsubscribe(self, key, subscriber):
        """Remove subscriber from key; raises KeyError for an unknown key, ValueError if not subscribed."""
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.unsubscribe(newkey, subscriber)
        else:
            self._subscribers[key].remove(subscriber)

    def proxy(self, key, p, newkey=None):
        """Redirect reads, writes and (un)publish/(un)subscribe of key to p[newkey] (default: p[key])."""
        if key not in self:
            self.__missing__(key)
        if newkey is None:
            newkey = key
        self._proxies[key] = (p, newkey)

    def unproxy(self, key):
        """Remove the proxy of key, so that it uses its own value, publisher and subscribers again."""
        self._proxies[key] = None


# Test code
if __name__ == "__main__":
    import sys
    o = pubsub()

    # Non-existent key gets auto-created with None value
    print("Auto-created key 'foo' value:", o['foo'])

    # Add some subscribers
    # First is a bare function
    def print_len(x):
        print("len=%i" % (len(x), ))
    o.subscribe('foo', print_len)

    # The second is a class member function
    class subber(object):
        def __init__(self, param):
            self._param = param

        def printer(self, x):
            print(self._param, repr(x))
    s = subber('param')
    o.subscribe('foo', s.printer)

    # The third is a lambda function
    o.subscribe('foo', lambda x: sys.stdout.write('val=' + repr(x) + '\n'))

    # Update key 'foo', will notify subscribers
    print("Updating 'foo' with three subscribers:")
    o['foo'] = 'bar'

    # Remove first subscriber
    o.unsubscribe('foo', print_len)

    # Update now will only trigger second and third subscriber
    print("Updating 'foo' after removing a subscriber:")
    o['foo'] = 'bar2'

    # Publish a key as a function, in this case, a lambda function
    o.publish('baz', lambda: 42)
    print("Published value of 'baz':", o['baz'])

    # Unpublish the key
    o.unpublish('baz')

    # This will return None, as there is no publisher
    print("Value of 'baz' with no publisher:", o['baz'])

    # Set 'baz' key, it gets cached
    o['baz'] = 'bazzz'

    # Now will return cached value, since no provider
    print("Cached value of 'baz' after being set:", o['baz'])
