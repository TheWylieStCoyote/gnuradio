/*
 * Copyright 2026 Free Software Foundation, Inc.
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#include <pybind11/pybind11.h>

namespace py = pybind11;

#include <pmt/pmt.h>

// The C++ exceptions of PMT, as Python exception classes.
//
// Without these, pybind11 turns the exceptions into the Python exception that
// matches their standard base class: wrong_type (a std::invalid_argument)
// into a ValueError, the others (std::logic_errors) into a RuntimeError. Each
// class here derives from that exception, so code catching those keeps
// working, and adds
// - a class of its own to catch, with the name it has in C++,
// - pmt.error as the base of all of them,
// - the builtin exception that Python code would expect: an IndexError for
//   out_of_range, a NotImplementedError for notimplemented.

namespace {

PyObject* error_class = nullptr;
PyObject* exception_class = nullptr;
PyObject* wrong_type_class = nullptr;
PyObject* out_of_range_class = nullptr;
PyObject* notimplemented_class = nullptr;

PyObject* add_exception(py::module& m, const char* name, const char* doc, py::tuple bases)
{
    const std::string qualified_name = std::string("pmt.") + name;
    PyObject* cls =
        PyErr_NewExceptionWithDoc(qualified_name.c_str(), doc, bases.ptr(), nullptr);
    if (cls == nullptr) {
        throw py::error_already_set();
    }
    // The module keeps one reference, the pointer above another (for good)
    m.add_object(name, py::reinterpret_borrow<py::object>(cls));
    return cls;
}

} // namespace

void bind_pmt_exceptions(py::module& m)
{
    const auto builtin = [](PyObject* cls) {
        return py::reinterpret_borrow<py::object>(cls);
    };

    error_class = add_exception(m,
                                "error",
                                "Base class of the exceptions raised by PMT functions",
                                py::make_tuple(builtin(PyExc_Exception)));
    const py::object error = builtin(error_class);

    exception_class =
        add_exception(m,
                      "exception",
                      "A PMT function failed, for instance on malformed serialized data",
                      py::make_tuple(error, builtin(PyExc_RuntimeError)));
    const py::object exception = builtin(exception_class);

    wrong_type_class = add_exception(
        m,
        "wrong_type",
        "A PMT function was called with a PMT of a type it does not work on",
        py::make_tuple(error, builtin(PyExc_ValueError)));

    out_of_range_class =
        add_exception(m,
                      "out_of_range",
                      "An index is beyond the end of a PMT vector, tuple or list",
                      py::make_tuple(exception, builtin(PyExc_IndexError)));

    notimplemented_class =
        add_exception(m,
                      "notimplemented",
                      "The operation is not implemented for this type of PMT",
                      py::make_tuple(exception, builtin(PyExc_NotImplementedError)));

    // Translators registered later are tried first, so this one comes before
    // pybind11's handling of the standard exceptions.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const pmt::wrong_type& e) {
            PyErr_SetString(wrong_type_class, e.what());
        } catch (const pmt::out_of_range& e) {
            PyErr_SetString(out_of_range_class, e.what());
        } catch (const pmt::notimplemented& e) {
            PyErr_SetString(notimplemented_class, e.what());
        } catch (const pmt::exception& e) {
            PyErr_SetString(exception_class, e.what());
        }
    });
}
