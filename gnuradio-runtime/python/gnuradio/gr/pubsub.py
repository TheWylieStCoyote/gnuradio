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
    A dict whose items can be watched and computed: its keys can have
    subscribers, a publisher or a proxy.

    Functions subscribed to a key are called with the new value, in the
    order they subscribed, whenever the item is set. A function published
    for a key is called without arguments for the value whenever the item
    is read with ps[key], and its result is returned instead of the stored
    value. A key can also be passed on to another pubsub, see proxy(): it
    is then read from and written to a key of that pubsub. This lets the
    parts of an application share settings without knowing each other.

        >>> from gnuradio.gr.pubsub import pubsub
        >>> ps = pubsub()
        >>> ps.subscribe('freq', lambda value: print("tuned to", value))
        >>> ps['freq'] = 915e6
        tuned to 915000000.0
        >>> ps['freq']
        915000000.0
        >>> ps.publish('rate', lambda: 2 * 48000)
        >>> ps['rate']
        96000

    Reading a key that was never set makes an item with the value None:

        >>> ps['gain'] is None
        True
        >>> sorted(ps)
        ['freq', 'gain', 'rate']

    subscribe() and publish() are also decorators, and subscribed() keeps
    a subscriber for the time of a with block:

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
        """
        Implements ``ps[key] = val``: store the value, or set it in the
        pubsub the key is proxied to, then call the subscribers of the key
        with it. The subscribers are called in the thread that sets the
        item.

            >>> ps = pubsub()
            >>> ps.subscribe('freq', print)
            >>> ps['freq'] = 5
            5
        """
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
        """
        Implements ``ps[key]``: the value from the pubsub the key is
        proxied to, else what the publisher of the key returns, else the
        stored value. A key that is not there is made, with the value None.

            >>> ps = pubsub()
            >>> ps['freq'] = 5
            >>> ps['freq']
            5
            >>> ps['other'] is None
            True
        """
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
        """
        Make publisher, a function without arguments, provide the value of
        the key: it is called each time the item is read. A value that is
        set while there is a publisher is stored and given to the
        subscribers, but reading returns what the publisher returns.
        Without publisher, return a decorator doing that.

            >>> ps = pubsub()
            >>> ps.publish('answer', lambda: 42)
            >>> ps['answer']
            42
            >>> ps['answer'] = 7
            >>> ps['answer']
            42
        """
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
        """
        Have subscriber, a function of one argument, called with the new
        value each time the item is set, also when the value is the same as
        before. A key can have several subscribers; they are called in the
        order they were added. Without subscriber, return a decorator doing
        that.

            >>> ps = pubsub()
            >>> seen = []
            >>> ps.subscribe('freq', seen.append)
            >>> ps['freq'] = 5
            >>> ps['freq'] = 5
            >>> seen
            [5, 5]
        """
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
        """
        Remove the publisher of the key: reading the item returns the
        stored value again. Raises a KeyError for a key that was never
        used.

            >>> ps = pubsub()
            >>> ps['answer'] = 7
            >>> ps.publish('answer', lambda: 42)
            >>> ps.unpublish('answer')
            >>> ps['answer']
            7
        """
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.unpublish(newkey)
        else:
            self._publishers[key] = None

    def unsubscribe(self, key, subscriber):
        """
        Stop calling subscriber when the item is set. Raises a ValueError
        if it is not subscribed to the key, and a KeyError for a key that
        was never used.

            >>> ps = pubsub()
            >>> seen = []
            >>> ps.subscribe('freq', seen.append)
            >>> ps['freq'] = 5
            >>> ps.unsubscribe('freq', seen.append)
            >>> ps['freq'] = 6
            >>> seen
            [5]
        """
        if self._proxies[key] is not None:
            (p, newkey) = self._proxies[key]
            p.unsubscribe(newkey, subscriber)
        else:
            self._subscribers[key].remove(subscriber)

    def proxy(self, key, p, newkey=None):
        """
        Pass the key on to another pubsub: reading, setting, publish(),
        subscribe(), unpublish() and unsubscribe() of the key then act on
        the item newkey of the pubsub p. newkey is the same as key if it is
        not given.

            >>> radio, gui = pubsub(), pubsub()
            >>> gui.proxy('freq', radio, 'center_freq')
            >>> gui['freq'] = 915e6
            >>> radio['center_freq']
            915000000.0
            >>> radio['center_freq'] = 433e6
            >>> gui['freq']
            433000000.0
        """
        if key not in self:
            self.__missing__(key)
        if newkey is None:
            newkey = key
        self._proxies[key] = (p, newkey)

    def unproxy(self, key):
        """
        Stop passing the key on to another pubsub, see proxy(). The item
        then has the value that was stored here before it was proxied.

            >>> radio, gui = pubsub(), pubsub()
            >>> gui['freq'] = 100e6
            >>> gui.proxy('freq', radio)
            >>> gui['freq'] = 915e6
            >>> gui.unproxy('freq')
            >>> gui['freq'], radio['freq']
            (100000000.0, 915000000.0)
        """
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
