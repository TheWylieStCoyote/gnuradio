/*
 * Copyright 2026 Wylie Standage-Beier
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#ifndef INCLUDED_REPR_HELPERS_H
#define INCLUDED_REPR_HELPERS_H

#include <pybind11/pybind11.h>

#include <exception>
#include <memory>
#include <string>

/*
 * Helpers shared by the bindings that define a __repr__. Private to the bindings of
 * gnuradio.gr; not installed.
 */
namespace gr {
namespace python {

// Text for use in a repr: bytes that are not valid UTF-8 are escaped, not an error
inline pybind11::str repr_text(const std::string& s)
{
    PyObject* text = PyUnicode_DecodeUTF8(s.data(), s.size(), "backslashreplace");
    if (!text) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::str>(text);
}

// "<module.qualname DETAILS>", with the Python type of self and the details that
// describe(object) returns. T must be bound with a std::shared_ptr holder. An object
// that was never initialised (T.__new__(T)) and an object that cannot be described get
// the default repr, so that repr() does not raise.
template <class T, class F>
pybind11::object guarded_repr(pybind11::handle self, F describe)
{
    try {
        const auto obj = self.cast<std::shared_ptr<T>>();
        if (obj) {
            const pybind11::handle type = pybind11::type::handle_of(self);
            return pybind11::str("<{}.{} {}>")
                .format(
                    type.attr("__module__"), type.attr("__qualname__"), describe(*obj));
        }
    } catch (const std::exception&) {
        PyErr_Clear();
    }
    return pybind11::reinterpret_steal<pybind11::object>(
        PyBaseObject_Type.tp_repr(self.ptr()));
}

} // namespace python
} // namespace gr

#endif /* INCLUDED_REPR_HELPERS_H */
