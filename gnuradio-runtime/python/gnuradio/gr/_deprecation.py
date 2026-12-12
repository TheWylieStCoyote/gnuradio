#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
Deprecation notices through Python's warnings module.

The names in __all__ are pulled into the gnuradio.gr namespace.
"""

import functools
import inspect
import warnings

__all__ = ['deprecated', 'warn_deprecated']


def _check_arguments(message, since, category):
    if not isinstance(message, str):
        raise TypeError(
            f"deprecation message must be a str, not {type(message).__name__}; "
            "use @deprecated(\"what to use instead\")")
    if since is not None and not isinstance(since, str):
        # A float would turn "3.10" into "3.1".
        raise TypeError(f"since must be a version string or None, not {type(since).__name__}")
    if not (isinstance(category, type) and issubclass(category, Warning)):
        raise TypeError(f"category must be a Warning subclass, not {category!r}")


def _since_text(since):
    return f" since GNU Radio {since}" if since else ""


def warn_deprecated(message, *, since=None, category=DeprecationWarning, stacklevel=2):
    """
    Emit a deprecation warning for something that is not a callable.

    Use this for a deprecated argument, argument value or code path; use the
    deprecated() decorator for whole functions, methods and classes.

        def run(PUT, filename=None):
            if filename:
                gr.warn_deprecated("the filename argument has no effect")

    message is the complete notice. If since (a version string such as
    "3.11") is given, the warning text is
    "Deprecated since GNU Radio <since>: <message>", otherwise it is message
    unchanged.

    category can be any Warning subclass. Python hides DeprecationWarning
    unless it is triggered by code in __main__ (or a filter such as
    -W default asks for it), so use FutureWarning for notices that end users
    of an application have to see.

    stacklevel has the meaning it has for warnings.warn(): 1 attributes the
    warning to the line calling warn_deprecated(), the default of 2 to the
    caller of the function that contains that line.

        >>> import warnings
        >>> def tune(freq, filename=None):
        ...     if filename:
        ...         gr.warn_deprecated("the filename argument has no effect", since="3.11")
        ...     return freq
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     tune(915e6, "old.dat")
        915000000.0
        >>> print(caught[0].category.__name__, caught[0].message, sep=": ")
        DeprecationWarning: Deprecated since GNU Radio 3.11: the filename argument has no effect
    """
    _check_arguments(message, since, category)
    if since:
        message = f"Deprecated{_since_text(since)}: {message}"
    warnings.warn(message, category, stacklevel=stacklevel + 1)


def _add_note(doc, note):
    """Put the deprecation note in front of a docstring, which may be None."""
    if not doc:
        return note
    return note + "\n\n" + inspect.cleandoc(doc)


def _wrap_function(func, text, category):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        warn_deprecated(text, category=category)
        return func(*args, **kwargs)
    return wrapper


def _wrap_class(cls, text, category):
    original_init = cls.__init__

    if original_init is object.__init__:
        # The class relies on object.__init__. Overriding __init__ changes
        # how object.__new__ and object.__init__ treat extra arguments, so
        # keep the two cases that matter the way they were.
        def __init__(self, *args, **kwargs):
            warn_deprecated(text, category=category)
            if (args or kwargs) and type(self).__new__ is object.__new__:
                raise TypeError(f"{type(self).__name__}() takes no arguments")
    else:
        def __init__(self, *args, **kwargs):
            warn_deprecated(text, category=category)
            original_init(self, *args, **kwargs)

    __init__ = functools.wraps(original_init)(__init__)
    __init__.__qualname__ = f"{cls.__qualname__}.__init__"
    cls.__init__ = __init__
    return cls


def deprecated(message, *, since=None, category=DeprecationWarning):
    """
    Decorator that marks a function, method or class as deprecated.

        @gr.deprecated("use set_frequency() instead", since="3.11")
        def set_freq(self, f):
            return self.set_frequency(f)

    Every call of set_freq() emits

        DeprecationWarning: set_freq() is deprecated since GNU Radio 3.11:
        use set_frequency() instead

    and then calls the function unchanged. The warning is attributed to the
    line that makes the call, so users see where their own code needs to
    change, can filter the warning, and can turn it into an error, e.g. with
    python -W error::DeprecationWarning.

    message says what to use instead. since is an optional version string;
    without it the text is "<name>() is deprecated: <message>". category can
    be any Warning subclass: Python hides DeprecationWarning unless it is
    triggered by code in __main__, so use FutureWarning for notices that end
    users of an application have to see. Wrong argument types raise TypeError
    when the decorator is created, that is when the module is imported.

    The decorated object keeps its name, module and signature. Its docstring
    gets a leading "Deprecated since GNU Radio <since>: <message>" line, and
    message is stored in its __deprecated__ attribute.

    Methods are decorated like functions. With staticmethod, classmethod and
    property, put deprecated() closest to the function:

        @staticmethod
        @gr.deprecated("use make() instead")
        def create():
            ...

    The opposite order also works for staticmethod and classmethod, but not
    for property.

    A decorated class stays the same class, so isinstance(), subclassing and
    pickling are not affected. The warning is emitted by its __init__, which
    means when the class is instantiated. Instantiating a subclass warns too,
    as soon as the deprecated __init__ runs: at the instantiating line if the
    subclass inherits __init__, at its super().__init__() call if it has its
    own. A subclass that never calls the deprecated __init__ does not warn,
    and neither does unpickling or copying an instance.

    Warnings are not cached here; Python's filters decide. With the default
    action a warning is shown once per calling line. This is safe to use from
    a block's work function: the warning is raised in the calling scheduler
    thread, and with -W error it is an exception in that thread like any
    other.

    Python 3.13 has warnings.deprecated (PEP 702). This decorator does not
    depend on it and works on all Python versions GNU Radio supports. It
    differs by the since argument and the generated message text, and static
    type checkers do not know it; __deprecated__ follows the same convention.

        >>> import warnings
        >>> @gr.deprecated("use set_frequency() instead", since="3.11")
        ... def set_freq(f):
        ...     return f
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     set_freq(915e6)
        915000000.0
        >>> print(caught[0].message)
        set_freq() is deprecated since GNU Radio 3.11: use set_frequency() instead
        >>> set_freq.__deprecated__
        'use set_frequency() instead'
        >>> set_freq.__doc__
        'Deprecated since GNU Radio 3.11: use set_frequency() instead'
    """
    _check_arguments(message, since, category)

    def decorator(obj):
        if isinstance(obj, (staticmethod, classmethod)):
            return type(obj)(decorator(obj.__func__))
        if not callable(obj):
            raise TypeError(
                f"deprecated() cannot decorate {type(obj).__name__} objects; "
                "put it closest to the function")

        name = getattr(obj, '__name__', None) or repr(obj)
        text = f"{name}() is deprecated{_since_text(since)}: {message}"
        if isinstance(obj, type):
            result = _wrap_class(obj, text, category)
        else:
            result = _wrap_function(obj, text, category)
        result.__doc__ = _add_note(obj.__doc__, f"Deprecated{_since_text(since)}: {message}")
        result.__deprecated__ = message
        return result

    return decorator
