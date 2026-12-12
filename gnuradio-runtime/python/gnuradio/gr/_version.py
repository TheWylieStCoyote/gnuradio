#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
Version of the running GNU Radio as a string and as a comparable tuple.

``__version__`` is ``gr.version()`` without the leading ``v``.
``version_info`` is a named tuple ``(major, api, abi, patch, extra)`` that can
be compared like ``sys.version_info``:

    >>> from gnuradio import gr
    >>> gr.__version__ == gr.version().lstrip('v')
    True
    >>> gr.version_info._fields
    ('major', 'api', 'abi', 'patch', 'extra')
    >>> gr.version_info >= (3, 10)
    True
    >>> gr.version_info[:2] == (gr.version_info.major, gr.version_info.api)
    True

For a build from a git checkout the two are, for example,
``'3.11.0.0git-1239-g285dec2c'`` and ``version_info(major=3, api=11, abi=0,
patch=0, extra='git-1239-g285dec2c')``.

``major``, ``api``, ``abi`` and ``patch`` are always integers. ``extra`` is
the part of the version string that is not numeric: ``''`` for a release,
``'rc1'`` for a release candidate (``3.10.0.0-rc1``) and something like
``'git-1239-g285dec2c'`` for a build from a git checkout. A development
version is called ``3.11.0.0git``, so it has ``patch == 0``. Compare against
tuples of at most four integers; ``extra`` is informational and does not order
a release candidate or a git build before the release of the same number.
"""

import re
from collections import namedtuple

from .gr_python import version, major_version, api_version, minor_version

__all__ = ['__version__', 'version_info']

_version_info = namedtuple('version_info', ['major', 'api', 'abi', 'patch', 'extra'])

# Up to four dot separated numbers, optionally prefixed by "v"; the rest is
# kept as it is. Shapes produced by cmake/Modules/GrVersion.cmake:
#   3.10.9.2                     numbered release
#   3.10.0.0-rc1                 release candidate (VERSION_PATCH is "0-rc1")
#   v3.11.0.0git-1239-g285dec2c  git describe, relative to tag v3.11.0.0git
#   v3.11-compat-xxx-xunknown    development version built without git
#   g285dec2c                    git checkout without a reachable tag
_VERSION_RE = re.compile(r'v?([0-9]+)(?:\.([0-9]+))?(?:\.([0-9]+))?(?:\.([0-9]+))?(.*)', re.DOTALL)


def _to_int(text):
    """Return text as an int if it is a plain decimal number, else None."""
    if isinstance(text, str) and text.isascii() and text.isdigit():
        return int(text)
    return None


def _strip_v(version_string):
    """Return the version string without surrounding space and leading "v"."""
    text = str(version_string).strip()
    if text[:1] == 'v' and text[1:2].isdigit():
        text = text[1:]
    return text


def _parse_version(version_string, major='', api='', abi=''):
    """
    Build the version tuple from the strings the runtime reports.

    version_string is what gr.version() returns; major, api and abi are what
    gr.major_version(), gr.api_version() and gr.minor_version() return. Those
    three are set directly by the build system, while the version string of a
    development build comes from "git describe" and may lack components or
    refer to an older tag. So where one of them is a number it is used, and
    the version string supplies only what is left: the missing components, the
    patch number and the non-numeric rest.

    This never raises. If the version string does not start with a number,
    the result is made of major, api and abi (0 where they are not numbers),
    patch 0 and the whole version string as extra.
    """
    known = [0, 0, 0]
    try:
        known = [_to_int(part) for part in (major, api, abi)]
        match = _VERSION_RE.fullmatch(_strip_v(version_string))
        if match is None:
            raise ValueError(version_string)
        parsed = [_to_int(part) for part in match.groups()[:4]]
        numbers = [p if k is None else k for k, p in zip(known + [None], parsed)]
        extra = match.group(5).strip().lstrip('-._+')
        return _version_info(*[n or 0 for n in numbers], extra)
    except Exception:
        try:
            extra = str(version_string).strip()
        except Exception:
            extra = ''
        return _version_info(*[n or 0 for n in known], 0, extra)


def _running_version():
    """Return (__version__, version_info) of the runtime; never raises."""
    try:
        raw = version()
    except Exception:
        raw = ''
    parts = []
    for part in (major_version, api_version, minor_version):
        try:
            parts.append(part())
        except Exception:
            parts.append('')
    try:
        text = _strip_v(raw)
    except Exception:
        text = ''
    return text, _parse_version(raw, *parts)


__version__, version_info = _running_version()
