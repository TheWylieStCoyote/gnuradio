/*
 * Copyright 2026 Wylie Standage-Beier
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#ifndef INCLUDED_GR_PYTHON_PATH_ARG_H
#define INCLUDED_GR_PYTHON_PATH_ARG_H

#include <pybind11/pybind11.h>

#include <string>
#include <utility>

namespace gr {
namespace python {

/*!
 * \brief File or directory name argument of a Python binding
 *
 * Use this as the parameter type of a bound lambda in place of
 * std::string where the argument names a file or a directory:
 *
 * \code
 * .def("add_config_file",
 *      [](prefs& self, const gr::python::path_arg& configfile) {
 *          self.add_config_file(configfile.str);
 *      },
 *      py::arg("configfile"))
 * \endcode
 *
 * Everything pybind11 converts to std::string is accepted exactly as
 * before (str, and bytes taken as they are). In addition, an object
 * whose type has __fspath__ (pathlib.Path, os.DirEntry, ...) is accepted
 * and converted like os.fspath() does. Anything else is refused the same
 * way a std::string parameter refuses it, and the parameter is shown as
 * "str" in the signature, so the TypeError text is the one a std::string
 * parameter produces.
 *
 * An exception raised by __fspath__ itself is passed on to the caller.
 *
 * pybind11 has its own std::filesystem::path conversion
 * (pybind11/stl/filesystem.h), but only since 2.7.
 */
struct path_arg {
    std::string str;
};

} // namespace python
} // namespace gr

namespace pybind11 {
namespace detail {

template <>
struct type_caster<gr::python::path_arg> {
public:
    PYBIND11_TYPE_CASTER(gr::python::path_arg, make_caster<std::string>::name);

    bool load(handle src, bool convert)
    {
        if (!src) {
            return false;
        }
        if (load_string(src, convert)) {
            return true;
        }
        // os.fspath() looks __fspath__ up on the type, not on the instance
        if (!PyObject_HasAttrString((PyObject*)Py_TYPE(src.ptr()), "__fspath__")) {
            return false;
        }
        object path = reinterpret_steal<object>(PyOS_FSPath(src.ptr()));
        if (!path) {
            throw error_already_set();
        }
        return load_string(path, convert);
    }

    // Arguments only: there is no conversion of a path_arg back to Python.
    static handle cast(const gr::python::path_arg& src, return_value_policy, handle)
    {
        return pybind11::str(src.str).release();
    }

private:
    bool load_string(handle src, bool convert)
    {
        make_caster<std::string> conv;
        if (!conv.load(src, convert)) {
            return false;
        }
        value.str = std::move(static_cast<std::string&>(conv));
        return true;
    }
};

} // namespace detail
} // namespace pybind11

#endif /* INCLUDED_GR_PYTHON_PATH_ARG_H */
