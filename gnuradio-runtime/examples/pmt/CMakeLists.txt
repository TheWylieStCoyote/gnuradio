# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

include(GrPython)

gr_python_install(PROGRAMS pmt_python_api.py DESTINATION ${GR_PKG_DATA_DIR}/examples/pmt)
