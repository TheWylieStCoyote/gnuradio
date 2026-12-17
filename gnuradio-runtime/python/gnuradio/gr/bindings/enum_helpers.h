/*
 * Copyright 2026 Wylie Standage-Beier
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#ifndef INCLUDED_GR_PYTHON_ENUM_HELPERS_H
#define INCLUDED_GR_PYTHON_ENUM_HELPERS_H

#include <pybind11/pybind11.h>

#include <algorithm>
#include <cctype>
#include <string>

/*
 * Helpers that make the bound C++ enums nicer to use from Python without
 * changing what is already there: the members, their names and reprs, and the
 * constants exported to the module all stay as they are.
 *
 * This header is private to the bindings of this directory; it is not
 * installed.
 */
namespace gr {
namespace python {

inline std::string enum_name_upper(std::string name)
{
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return name;
}

/*!
 * Look a member of the bound enum \p enum_cls up by \p name.
 *
 * The comparison ignores case, and the common C \p prefix of the member names
 * ("TPP_" for "TPP_DONT") may be left out. The names come from the
 * `__members__` of the enum, so this cannot drift from the enum itself.
 *
 * \throws pybind11::value_error (a Python ValueError) listing the valid names
 * if \p name is not one of them.
 */
inline pybind11::object enum_member_from_name(const pybind11::handle& enum_cls,
                                              const std::string& prefix,
                                              const std::string& name)
{
    namespace py = pybind11;

    const std::string wanted = enum_name_upper(name);
    const std::string prefixed = enum_name_upper(prefix) + wanted;
    const py::dict members = enum_cls.attr("__members__");

    std::string valid;
    for (const auto& member : members) {
        const std::string key = py::cast<std::string>(member.first);
        const std::string upper = enum_name_upper(key);
        if (upper == wanted || upper == prefixed) {
            return py::reinterpret_borrow<py::object>(member.second);
        }
        if (!valid.empty()) {
            valid += ", ";
        }
        valid += key;
    }

    std::string msg = "'" + name + "' is not a valid " +
                      py::cast<std::string>(enum_cls.attr("__name__")) +
                      " name; valid names are: " + valid + " (case is ignored";
    if (!prefix.empty()) {
        msg += ", the " + prefix + " prefix is optional";
    }
    msg += ")";
    throw py::value_error(msg);
}

/*!
 * Add the conveniences to the bound enum \p enum_cls; call this after the last
 * `.value()`.
 *
 * - `from_name(name)`, a static method returning the member called \p name as
 *   enum_member_from_name() finds it.
 * - If \p prefix is not empty, every member `<prefix>X` is also reachable as
 *   the class attribute `X`. These are the very same objects, not new
 *   members: `__members__`, `name`, `repr()` and the constants exported to
 *   the module do not change. A short name that is already an attribute of
 *   the class (`name`, `value`, ...) is left alone.
 * - The docstring of the class becomes a plain string. pybind11 generates it
 *   (the text given to `py::enum_` plus the list of the members and their
 *   docs) in a static property, which `cls.__doc__` evaluates but `help(cls)`
 *   does not find. The text is the same; it only has to be complete by now.
 */
template <typename T>
void enum_add_names(pybind11::enum_<T>& enum_cls, const std::string& prefix = "")
{
    namespace py = pybind11;

    const py::dict members = enum_cls.attr("__members__");
    for (const auto& member : members) {
        const std::string key = py::cast<std::string>(member.first);
        if (prefix.empty() || key.size() <= prefix.size() ||
            key.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const std::string alias = key.substr(prefix.size());
        if (!py::hasattr(enum_cls, alias.c_str())) {
            enum_cls.attr(alias.c_str()) = member.second;
        }
    }

    const py::str doc = enum_cls.attr("__doc__");
    py::delattr(enum_cls, "__doc__");
    enum_cls.attr("__doc__") = doc;

    enum_cls.def_static(
        "from_name",
        [prefix](const py::str& name) {
            return enum_member_from_name(
                py::type::of<T>(), prefix, py::cast<std::string>(name));
        },
        py::arg("name"),
        "Return the member with the given name. Case is ignored and the common "
        "prefix of the member names may be left out.");
}

/*!
 * Convert \p name to a value of the bound enum \p T, for the overloads that
 * accept a name where the enum is expected. Uses `from_name` of the enum
 * class, which enum_add_names() must have added.
 */
template <typename T>
T enum_from_name(const pybind11::str& name)
{
    namespace py = pybind11;

    return py::type::of<T>().attr("from_name")(name).template cast<T>();
}

} // namespace python
} // namespace gr

#endif /* INCLUDED_GR_PYTHON_ENUM_HELPERS_H */
