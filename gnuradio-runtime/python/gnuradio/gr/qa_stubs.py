#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Keeps the type stubs (*.pyi) of gnuradio.gr in step with the package.

The stubs are read with ast and compared with the modules: the names, the
members of the classes, and the names and defaults of the arguments. When
a test here fails after a change of the API, change the stub that the
message names. No type checker is needed for that; if mypy is installed,
it is also run over the stubs and over two pieces of user code.
"""

import ast
import importlib
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import tempfile

import numpy

from gnuradio import gr, gr_unittest
from gnuradio.gr import gr_python

SRCDIR = os.environ.get('srcdir', os.path.dirname(os.path.abspath(__file__)))

# Declared in gr_python.pyi, bound only in a build with ControlPort
CTRLPORT_ONLY = re.compile(r'(DISP[A-Z]+|KNOB[A-Z]+|RPC_PRIVLVL_[A-Z]+|KnobType|priv_lvl_t|'
                           r'rpcmanager|rpcserver_booter_base)$')

# Arguments that the stubs name differently from the module, on purpose
DELIBERATE = {
    # (*args, **kwargs) in the base class, to be defined by the block
    'gateway.gateway_block.work',
    'gateway.gateway_block.general_work',
    # static in C++, bound as a method whose first argument is called self
    'gr_python.rpcmanager.register_booter',
}

# Python code that a type checker has to accept
GOOD_CODE = '''
import numpy
import pmt
from gnuradio import gr


class source(gr.sync_block):
    def __init__(self) -> None:
        gr.sync_block.__init__(self, name="source", in_sig=None, out_sig=[numpy.float32])
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)
        self.left = 100

    def handle(self, msg: pmt.pmt_base) -> None:
        self.logger.info("message")

    def work(self, input_items, output_items):
        n = min(self.left, len(output_items[0]))
        output_items[0][:n] = 1.0
        tag = gr.tag_t()
        tag.offset = self.nitems_written(0)
        tag.key = pmt.intern("k")
        tag.value = pmt.PMT_T
        self.add_item_tag(0, tag)
        self.add_item_tag(0, self.nitems_written(0), pmt.intern("k"), pmt.PMT_T)
        self.left -= n
        return n if n else -1


class sink(gr.basic_block):
    def __init__(self) -> None:
        super().__init__("sink", [(numpy.complex64, 4), "float32"], [])
        self.offsets: list = []

    def general_work(self, input_items: list, output_items: list) -> int:
        n = len(input_items[0])
        nread: int = self.nitems_read(0)
        for t in self.get_tags_in_window(0, 0, n):
            self.offsets.append(t.offset)
            key: pmt.pmt_base = t.key
        tags: list = self.get_tags_in_range(0, nread, nread + n, pmt.intern("k"))
        first: gr.tag_t = tags[0]
        self.consume(0, n)
        self.consume_each(0)
        return 0


class hier(gr.hier_block2):
    def __init__(self) -> None:
        gr.hier_block2.__init__(self, "hier", gr.io_signature(1, 1, gr.sizeof_float),
                                gr.io_signature.makev(1, 1, [gr.sizeof_float]))
        self.connect(self, self)
        self.message_port_register_hier_in("in")
        name: str = self.name()


tb = gr.top_block("demo")
src = source()
snk = sink()
tb.connect(src, hier(), (snk, 1))
tb.connect((src, 0), (snk, 0))
tb.msg_connect(src, "out", snk, "in")
tb.msg_connect((src, pmt.intern("out")), (snk, pmt.intern("in")))
tb.start()
tb.lock()
tb.unlock()
tb.stop()
tb.wait()
tb.run()
tb.run(1000)
edges: str = tb.edge_list()
sig: gr.io_signature = gr.io_signature(1, 1, gr.sizeof_gr_complex)
size: int = sig.sizeof_stream_item(0)
made: gr.io_signature = gr.io_signaturev(1, 1, [4])
log = gr.logger("demo")
log.set_level("debug")
log.set_level(gr.log_levels.debug)
log.warn("text")
gr.log.info("text")
level: str = gr.prefs().get_string("LOG", "log_level", "info")
version: str = gr.version()
ticks: int = gr.high_res_timer_now()
status: gr.rt_status_t = gr.enable_realtime_scheduling()
ok: bool = status == gr.RT_OK
policy: gr.tag_propagation_policy_t = src.tag_propagation_policy()
src.set_tag_propagation_policy(gr.TPP_DONT)
port: pmt.pmt_base = gr.msgport_names.pdus()
kind: gr.types.vector_type = gr.types.byte_t
ptag: gr.PythonTag = gr.tag_to_python(gr.tag_t())
end = gr.endpoint(src.to_basic_block(), 0)
'''

# Python code with one mistake in each line marked E, and none elsewhere
BAD_CODE = '''
from gnuradio import gr

tb = gr.top_block()
tb.conect()  # E
tb.start("x")  # E
tb.connect(1, 2)  # E
gr.io_signature(1, 1)  # E
gr.logger()  # E
tag = gr.tag_t()
tag.offset = "x"  # E
tag.ofset  # E
gr.sizeof_complex  # E
gr.version(1)  # E


class block(gr.sync_block):
    def __init__(self) -> None:
        gr.sync_block.__init__(self, "block", None)  # E
        self.consum(0, 1)  # E
        self.nitems_read("a")  # E
        text: str = self.nitems_read(0)  # E
        self.connect(self)  # E
'''


def public(names):
    return {name for name in names if not name.startswith('_')}


class stub_class(object):
    """ A class statement of a stub: its bases and what its body declares """

    def __init__(self, stub, node):
        self.stub = stub
        self.name = node.name
        self.bases = [ast.dump(base) if not isinstance(base, ast.Name) else base.id for base in node.bases]
        self.functions = {}   # name -> the def statements (several if overloaded)
        self.properties = set()
        self.variables = set()
        self.classes = {}
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                decorators = {ast.dump(d) for d in item.decorator_list}
                if any("'property'" in d or "'setter'" in d for d in decorators):
                    self.properties.add(item.name)
                else:
                    self.functions.setdefault(item.name, []).append(item)
            elif isinstance(item, ast.AnnAssign):
                self.variables.add(item.target.id)
            elif isinstance(item, ast.Assign):
                self.variables.update(target.id for target in item.targets)
            elif isinstance(item, ast.ClassDef):
                self.classes[item.name] = stub_class(stub, item)

    def mro(self):
        """ This class and the classes of the stubs it derives from """
        found = [self]
        for base in self.bases:
            cls = self.stub.find_class(base)
            if cls is not None:
                found.extend(c for c in cls.mro() if c not in found)
        return found

    def members(self):
        names = set()
        for cls in self.mro():
            names.update(cls.functions, cls.properties, cls.variables, cls.classes)
        return names

    def function(self, name):
        for cls in self.mro():
            if name in cls.functions:
                return cls.functions[name]
        return None


class stub_file(object):
    """ The top level of one .pyi file """

    files = {}

    @classmethod
    def get(cls, module):
        if module not in cls.files:
            cls.files[module] = cls(module)
        return cls.files[module]

    def __init__(self, module):
        self.module = module
        with open(os.path.join(SRCDIR, module + '.pyi')) as f:
            tree = ast.parse(f.read())
        self.classes = {}
        self.functions = {}
        self.variables = set()
        self.imports = {}     # name here -> (module, name there)
        self.star_imports = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                self.classes[node.name] = stub_class(self, node)
            elif isinstance(node, ast.FunctionDef):
                self.functions.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.AnnAssign):
                self.variables.add(node.target.id)
            elif isinstance(node, ast.Assign):
                self.variables.update(target.id for target in node.targets)
            elif isinstance(node, ast.ImportFrom) and node.level == 1:
                for alias in node.names:
                    if alias.name == '*':
                        self.star_imports.append(node.module)
                    else:
                        self.imports[alias.asname or alias.name] = (node.module, alias.name)

    def find_class(self, name):
        if name in self.classes:
            return self.classes[name]
        if name in self.imports:
            module, there = self.imports[name]
            return stub_file.get(module).find_class(there)
        return None

    def defined(self):
        """ The public names this stub declares itself """
        return public(set(self.classes) | set(self.functions) | self.variables)

    def exported(self):
        """ The public names an import of the module gives: name -> module that declares it """
        names = {}
        for module in self.star_imports:
            names.update(stub_file.get(module).exported())
        for name, (module, there) in self.imports.items():
            # 'import x as x' is how a stub exports what it imports
            if name == there and not name.startswith('_'):
                names[name] = module
        names.update((name, self.module) for name in self.defined())
        return names


def split_arguments(text):
    """ Split the argument list of a pybind11 signature at its top level commas """
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char in '[(<':
            depth += 1
        elif char in '])>':
            depth -= 1
        elif char == ',' and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def nameless(name):
    """ pybind11 calls an argument without a name arg0, arg1, ...; a stub gives it a name that starts with __ """
    return '?' if re.match(r'(__\w+|arg\d+)$', name) else name


def pybind_signatures(obj, name):
    """ The lines of a pybind11 docstring that give signatures of name """
    lines = []
    for line in (getattr(obj, '__doc__', None) or '').splitlines():
        match = re.match(r'(?:\d+\. )?(\w+)\((.*)\) -> ', line.strip())
        if match and match.group(1) == name:
            lines.append(line.strip())
    return lines


def pybind_arguments(obj, name):
    """ The (name, has a default) lists of the overloads of a bound function, without self """
    overloads = set()
    for line in pybind_signatures(obj, name):
        text = re.match(r'(?:\d+\. )?\w+\((.*)\) -> ', line).group(1)
        arguments = [(nameless(part.split(':')[0].strip()), ' = ' in part) for part in split_arguments(text)]
        if arguments and arguments[0][0] == 'self':
            arguments = arguments[1:]
        overloads.add(tuple(arguments))
    return overloads


def python_arguments(function, method):
    parameters = list(inspect.signature(function, follow_wrapped=False).parameters.values())
    if method:
        parameters = parameters[1:]
    stars = {inspect.Parameter.VAR_POSITIONAL: '*', inspect.Parameter.VAR_KEYWORD: '**'}
    return tuple((stars.get(p.kind, '') + p.name, p.default is not p.empty) for p in parameters)


def stub_arguments(node, method):
    """ The same for a def statement of a stub """
    args = node.args
    static = any(isinstance(d, ast.Name) and d.id == 'staticmethod' for d in node.decorator_list)
    defaults = [False] * (len(args.args) - len(args.defaults)) + [True] * len(args.defaults)
    arguments = [(nameless(arg.arg), default) for arg, default in zip(args.args, defaults)]
    if method and not static:
        arguments = arguments[1:]
    if args.vararg:
        arguments.append(('*' + args.vararg.arg, False))
    arguments.extend((arg.arg, default is not None) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        arguments.append(('**' + args.kwarg.arg, False))
    return tuple(arguments)


class test_stubs(gr_unittest.TestCase):

    def setUp(self):
        if not os.path.exists(os.path.join(SRCDIR, '__init__.pyi')):
            self.skipTest("the stubs are not in " + SRCDIR)
        stub_file.files.clear()
        self.have_ctrlport = hasattr(gr_python, 'rpcmanager')

    def without_ctrlport(self, names):
        if self.have_ctrlport:
            return set(names)
        return {name for name in names if not CTRLPORT_ONLY.match(name)}

    def assertNothing(self, names, message):
        if names:
            self.fail("%s:\n  %s" % (message, "\n  ".join(sorted(names))))

    def test_001_every_module_has_a_stub(self):
        modules = {name[:-3] for name in os.listdir(SRCDIR) if name.endswith('.py') and not name.startswith('qa_')}
        modules.add('gr_python')
        stubs = {name[:-4] for name in os.listdir(SRCDIR) if name.endswith('.pyi')}
        self.assertNothing(modules - stubs, "modules of gnuradio.gr without a .pyi file (write one, and "
                           "add it to the install() of the stubs in CMakeLists.txt)")
        self.assertNothing(stubs - modules, ".pyi files without a module")
        self.assertTrue(os.path.exists(os.path.join(SRCDIR, 'py.typed')))
        with open(os.path.join(SRCDIR, 'CMakeLists.txt')) as f:
            cmake = f.read()
        for name in sorted(stubs):
            self.assertIn(name + '.pyi', cmake, "not installed by CMakeLists.txt")

    # The compiled module

    def draft(self, owner, name):
        """ What to tell the developer about a binding the stub lacks """
        obj = getattr(owner, name)
        lines = pybind_signatures(obj, name) or [repr(obj)]
        return "%s.%s:  %s" % (owner.__name__.split('.')[-1], name, "  |  ".join(lines))

    def check_compiled(self, runtime, stub, where):
        """ Compare a bound class, or a submodule that the stub writes as a class, with its stub """
        declared = self.without_ctrlport(public(stub.members()))
        bound = public(dir(runtime))
        self.assertNothing({self.draft(runtime, name) for name in bound - declared},
                           "bound in %s, but not declared in gr_python.pyi (add them to the class; if the "
                           "class has an _*_api class there, to that one)" % where)
        self.assertNothing(declared - bound, "declared in %s of gr_python.pyi, but not bound" % where)
        for name in sorted(bound | ({'__init__', '__call__', '__lt__'} & set(vars(runtime)))):
            obj = getattr(runtime, name)
            if inspect.isclass(obj):
                self.check_compiled(obj, self.nested(stub, name), where + '.' + name)
                continue
            expected = pybind_arguments(obj, name)
            nodes = stub.function(name)
            if isinstance(inspect.getattr_static(runtime, name), property):
                self.assertIsNone(nodes, "%s.%s is a property, gr_python.pyi declares a function" % (where, name))
                continue
            if not expected or 'gr_python.%s.%s' % (runtime.__name__, name) in DELIBERATE:
                continue
            self.assertIsNotNone(nodes, "%s.%s is a function, gr_python.pyi declares something else" % (where, name))
            self.assertEqual({stub_arguments(node, True) for node in nodes}, expected,
                             "arguments (name, has a default) of %s.%s in gr_python.pyi and in the "
                             "binding: %s" % (where, name, self.draft(runtime, name)))

    def nested(self, stub, name):
        for cls in stub.mro():
            if name in cls.classes:
                return cls.classes[name]
        self.fail("no class %s in class %s of gr_python.pyi" % (name, stub.name))

    def test_002_compiled_module(self):
        stub = stub_file.get('gr_python')
        declared = self.without_ctrlport(stub.defined())
        bound = public(dir(gr_python))
        self.assertNothing({self.draft(gr_python, name) for name in bound - declared},
                           "bound in gr_python, but not declared in gr_python.pyi (declare them there, and "
                           "list them in the import of __init__.pyi)")
        self.assertNothing(declared - bound, "declared in gr_python.pyi, but not bound in gr_python")
        for name in sorted(bound):
            obj = getattr(gr_python, name)
            if inspect.isclass(obj) or inspect.ismodule(obj):
                self.assertIn(name, stub.classes, "gr_python.pyi has to declare %s as a class" % name)
                self.check_compiled(obj, stub.classes[name], name)
            elif callable(obj):
                self.assertIn(name, stub.functions, "gr_python.pyi has to declare %s as a function" % name)
                self.assertEqual({stub_arguments(node, False) for node in stub.functions[name]},
                                 pybind_arguments(obj, name),
                                 "arguments (name, has a default) of %s in gr_python.pyi and in the "
                                 "binding: %s" % (name, self.draft(gr_python, name)))
            else:
                self.assertIn(name, stub.variables, "gr_python.pyi has to declare %s as a variable" % name)

    def test_003_enumerations(self):
        # the values are module attributes too, of the type of the enumeration
        stub = stub_file.get('gr_python')
        for name in sorted(public(dir(gr_python))):
            cls = getattr(gr_python, name)
            if inspect.isclass(cls) and hasattr(cls, '__members__'):
                self.assertEqual(stub.classes[name].bases, ['_pybind_enum'], name)
                self.assertEqual(set(cls.__members__), stub.classes[name].variables, name)

    # The modules written in Python

    def test_004_python_modules(self):
        for module in ('exceptions', 'gateway', 'hier_block2', 'packet_utils', 'pubsub', 'tag_utils', 'top_block'):
            runtime = importlib.import_module('gnuradio.gr.' + module)
            stub = stub_file.get(module)
            where = module + '.pyi'
            here = {name for name, obj in vars(runtime).items()
                    if (inspect.isclass(obj) or inspect.isfunction(obj)) and obj.__module__ == runtime.__name__}
            self.assertNothing(public(here) - stub.defined(),
                               "defined in %s.py, but not declared in %s" % (module, where))
            self.assertNothing(stub.defined() - public(here),
                               "declared in %s, but not defined in %s.py" % (where, module))
            for name in sorted(public(here)):
                obj = getattr(runtime, name)
                if inspect.isfunction(obj):
                    self.check_arguments(obj, stub.functions[name], False, '%s.%s' % (module, name))
                    continue
                cls = stub.classes[name]
                own = {member for member, value in vars(obj).items()
                       if inspect.isfunction(value) or isinstance(value, property)}
                self.assertNothing(public(own) - cls.members(),
                                   "defined in class %s of %s.py, but not declared in %s" % (name, module, where))
                self.assertNothing({member for member in public(cls.functions) if not hasattr(obj, member)},
                                   "declared in class %s of %s, but not defined in %s.py" % (name, where, module))
                for member in sorted(public(own) | ({'__init__'} & set(vars(obj)))):
                    if inspect.isfunction(vars(obj)[member]) and cls.function(member):
                        self.check_arguments(vars(obj)[member], cls.function(member), True,
                                             '%s.%s.%s' % (module, name, member))

    def check_arguments(self, function, nodes, method, where):
        if where in DELIBERATE:
            return
        expected = python_arguments(function, method)
        for node in nodes:
            declared = stub_arguments(node, method)
            if len(nodes) > 1:
                # an overload may leave out arguments at the end
                declared = tuple((name, default or len(declared) < len(expected)) for name, default in declared)
                self.assertEqual(tuple(name for name, _ in declared),
                                 tuple(name for name, _ in expected[:len(declared)]),
                                 "names of the arguments of %s in the stub and in the module" % where)
            else:
                self.assertEqual(declared, expected,
                                 "arguments (name, has a default) of %s in the stub and in the module" % where)

    def check_object(self, obj, forwarded, module, name):
        """ Every public attribute of an object, with those it forwards, against a class of a stub """
        declared = self.without_ctrlport(public(stub_file.get(module).classes[name].members()))
        present = public(dir(obj)) | public(dir(forwarded) if forwarded is not None else ())
        self.assertNothing(present - declared, "attributes of a gr.%s that %s.pyi does not declare (a method of "
                           "the C++ class goes to its _*_api class in gr_python.pyi, anything else to %s.pyi)"
                           % (name, module, module))
        self.assertNothing(declared - present, "declared for gr.%s in %s.pyi, but not there" % (name, module))

    def test_005_forwarded_members(self):
        # top and hierarchical blocks copy the methods of the C++ object onto
        # themselves, Python blocks pass attribute access on to self.gateway
        signature = gr.io_signature(1, 1, gr.sizeof_float)
        self.check_object(gr.hier_block2("hier", signature, signature), None, 'hier_block2', 'hier_block2')
        self.check_object(gr.top_block("top"), None, 'top_block', 'top_block')
        for name, arguments in (('basic_block', ()), ('sync_block', ()), ('decim_block', (2,)),
                                ('interp_block', (2,))):
            block = getattr(gr, name)(name, [numpy.float32], [numpy.float32], *arguments)
            self.check_object(block, block.gateway, 'gateway', name)
        tag = gr.PythonTag()
        self.assertEqual(public(vars(tag)), stub_file.get('tag_utils').classes['PythonTag'].variables)

    # The package

    def test_006_package(self):
        exported = stub_file.get('__init__').exported()
        declared = self.without_ctrlport(exported)
        present = set()
        for name in public(dir(gr)):
            obj = getattr(gr, name)
            # Modules that __init__.py and the modules it takes everything from
            # import for themselves, and the submodules of the package, are
            # visible in gr; so are two variables of __init__.py when it runs in
            # a build tree. The submodules of gr_python are part of the API.
            if inspect.ismodule(obj) and getattr(gr_python, name, None) is not obj:
                continue
            if name in ('dirname', 'filename'):
                continue
            present.add(name)
        self.assertNothing(present - declared, "in gnuradio.gr, but not in __init__.pyi")
        self.assertNothing(declared - present, "in __init__.pyi, but not in gnuradio.gr")
        for name in sorted(present):
            obj = getattr(gr, name)
            if (inspect.isclass(obj) or inspect.isroutine(obj)) and exported[name] != '__init__':
                self.assertEqual(obj.__module__, 'gnuradio.gr.' + exported[name],
                                 "__init__.pyi takes %s from another module than __init__.py" % name)

    # A type checker, if there is one

    def run_mypy(self, directory, arguments):
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        # the stubs are read from the source tree, where gnuradio and pmt are
        # side by side
        path = [os.path.dirname(os.path.dirname(SRCDIR))]
        if not os.path.exists(os.path.join(path[0], 'pmt', '__init__.pyi')):
            # pmt has no stubs here: say just enough about it
            os.makedirs(os.path.join(directory, 'pmt'), exist_ok=True)
            with open(os.path.join(directory, 'pmt', '__init__.pyi'), 'w') as f:
                f.write("from typing import Any\nclass pmt_base: ...\ndef __getattr__(name: str) -> Any: ...\n")
            path.insert(0, directory)
        environment['MYPYPATH'] = os.pathsep.join(path)
        command = [sys.executable, '-m', 'mypy', '--no-incremental', '--cache-dir', os.path.join(directory, 'cache'),
                   '--no-error-summary', '--no-color-output'] + arguments
        done = subprocess.run(command, cwd=directory, env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)
        return done.returncode, done.stdout

    def test_007_mypy(self):
        if importlib.util.find_spec('mypy') is None:
            self.skipTest("mypy is not installed")
        stubs = sorted(os.path.join(SRCDIR, name) for name in os.listdir(SRCDIR) if name.endswith('.pyi'))
        with tempfile.TemporaryDirectory() as directory:
            for name, code in (('good.py', GOOD_CODE), ('bad.py', BAD_CODE)):
                with open(os.path.join(directory, name), 'w') as f:
                    f.write(code)
            status, output = self.run_mypy(directory, stubs)
            self.assertEqual(status, 0, "mypy on the stubs:\n" + output)
            status, output = self.run_mypy(directory, ['good.py'])
            self.assertEqual(status, 0, "mypy on code that is right:\n" + output)
            status, output = self.run_mypy(directory, ['bad.py'])
            found = {int(match.group(1)) for match in re.finditer(r'^bad\.py:(\d+): error', output, re.MULTILINE)}
            expected = {number for number, line in enumerate(BAD_CODE.splitlines(), 1) if line.endswith('# E')}
            self.assertEqual(found, expected, "lines of bad.py with an error:\n" + output)


if __name__ == '__main__':
    gr_unittest.run(test_stubs)
