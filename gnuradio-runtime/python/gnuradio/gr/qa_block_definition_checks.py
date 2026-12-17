#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import functools
import inspect
import warnings

import numpy

from gnuradio import gr, gr_unittest


def here():
    """Line number of the caller"""
    return inspect.currentframe().f_back.f_lineno


class recorded(warnings.catch_warnings):
    """Record all warnings, whatever filters are active outside"""

    def __init__(self):
        super().__init__(record=True)

    def __enter__(self):
        log = super().__enter__()
        warnings.simplefilter("always")
        return log


class vector_source(gr.sync_block):
    def __init__(self, data):
        gr.sync_block.__init__(self, "source", in_sig=None, out_sig=[numpy.float32])
        self.data = numpy.array(data, dtype=numpy.float32)

    def work(self, input_items, output_items):
        n = min(len(self.data), len(output_items[0]))
        if n == 0:
            return -1
        output_items[0][:n] = self.data[:n]
        self.data = self.data[n:]
        return n


class vector_sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "sink", in_sig=[numpy.float32], out_sig=None)
        self.data = []

    def work(self, input_items, output_items):
        self.data.extend(input_items[0].tolist())
        return len(input_items[0])


class test_block_definition_checks(gr_unittest.TestCase):

    def assertWarnsOnce(self, log, line, *fragments):
        """One BlockDefinitionWarning, located at that line of this file"""
        self.assertEqual(len(log), 1, [str(w.message) for w in log])
        warning = log[0]
        self.assertIs(warning.category, gr.BlockDefinitionWarning)
        self.assertEqual(warning.filename, __file__)
        self.assertEqual(warning.lineno, line)
        for fragment in fragments:
            self.assertIn(fragment, str(warning.message))

    def assertSilent(self, log):
        self.assertEqual([str(w.message) for w in log], [])

    def test_002_work_with_too_few_parameters(self):
        with recorded() as log:
            line = here() + 2

            class one_parameter(gr.sync_block):
                def work(self, items):
                    return 0
        self.assertWarnsOnce(log, line, "one_parameter.work(self, items)",
                             "work(input_items, output_items)",
                             "def work(self, input_items, output_items):")

    def test_003_work_with_too_many_parameters(self):
        with recorded() as log:
            line = here() + 2

            class four_parameters(gr.sync_block):
                def work(self, noutput_items, input_items, output_items):
                    return 0
        self.assertWarnsOnce(log, line, "four_parameters.work")

    def test_004_work_without_self(self):
        with recorded() as log:
            line = here() + 2

            class no_self(gr.decim_block):
                def work(input_items, output_items):
                    return 0
        self.assertWarnsOnce(log, line, "no_self.work(input_items, output_items)")

    def test_005_general_work_signature(self):
        with recorded() as log:
            line = here() + 2

            class cxx_style(gr.basic_block):
                def general_work(self, noutput_items, ninput_items, input_items, output_items):
                    return 0
        self.assertWarnsOnce(log, line, "cxx_style.general_work",
                             "def general_work(self, input_items, output_items):")

    def test_006_forecast_signature(self):
        with recorded() as log:
            line = here() + 2

            class cxx_forecast(gr.basic_block):
                def forecast(self, noutput_items):
                    return [noutput_items]

                def general_work(self, input_items, output_items):
                    return 0
        self.assertWarnsOnce(log, line, "cxx_forecast.forecast(self, noutput_items)",
                             "def forecast(self, noutput_items, ninputs):")

    def test_007_start_and_stop_signature(self):
        with recorded() as log:
            line = here() + 2

            class hooks(gr.sync_block):
                def start(self, when):
                    return True

                def stop(self, *, force):
                    return True

                def work(self, input_items, output_items):
                    return 0
        self.assertEqual(len(log), 2)
        self.assertWarnsOnce(log[:1], line, "hooks.start(self, when)", "def start(self):")
        self.assertWarnsOnce(log[1:], line, "hooks.stop(self, *, force)", "def stop(self):")

    def test_008_general_work_in_a_sync_block(self):
        for base in (gr.sync_block, gr.decim_block, gr.interp_block):
            with recorded() as log:
                line = here() + 2

                class wrong_method(base):
                    def general_work(self, input_items, output_items):
                        return 0
            self.assertWarnsOnce(log, line, "wrong_method defines general_work() but no work()",
                                 "gr." + base.__name__, "is never called")

    def test_009_work_in_a_basic_block(self):
        with recorded() as log:
            line = here() + 2

            class wrong_method(gr.basic_block):
                def work(self, input_items, output_items):
                    return 0
            # reported at the class; not again for each block created
            block = wrong_method("b", [numpy.float32], [numpy.float32])
        self.assertWarnsOnce(log, line, "wrong_method defines work() but no general_work()",
                             "gr.basic_block", "derive from gr.sync_block")
        self.assertEqual(block.name(), "b")

    def test_010_correct_blocks_are_silent(self):
        with recorded() as log:
            class sync(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, "sync", [numpy.float32], [numpy.float32])

                def work(self, input_items, output_items):
                    return 0

                def start(self):
                    return True

                def stop(self):
                    return True

            class decim(gr.decim_block):
                def __init__(self):
                    super().__init__("decim", [numpy.float32], [numpy.float32], 2)

                def work(self, input_items, output_items):
                    return 0

            class interp(gr.interp_block):
                def __init__(self):
                    super().__init__(name="interp", in_sig=[numpy.float32], out_sig=[numpy.float32], interp=2)

                def work(self, input_items, output_items):
                    return 0

            class general(gr.basic_block):
                def __init__(self):
                    gr.basic_block.__init__(self, name="general", in_sig=[numpy.float32], out_sig=[numpy.float32])

                def forecast(self, noutput_items, ninputs):
                    return [noutput_items] * ninputs

                def general_work(self, input_items, output_items):
                    return 0

            blocks = [sync(), decim(), interp(), general()]
        self.assertSilent(log)
        self.assertEqual([b.name() for b in blocks], ["sync", "decim", "interp", "general"])

    def test_011_flexible_signatures_are_silent(self):
        with recorded() as log:
            class star_args(gr.sync_block):
                def work(self, *args):
                    return 0

                def start(self, *args, **kwargs):
                    return True

            class everything(gr.basic_block):
                def general_work(*args, **kwargs):
                    return 0

                def forecast(self, noutput_items, ninputs=1):
                    return [noutput_items]

            class optional(gr.sync_block):
                def work(self, input_items, output_items=None, debug=False, *, verbose=False):
                    return 0

                def stop(self, force=False):
                    return True

            class short_names(gr.interp_block):
                def work(self, _, out):
                    return 0
        self.assertSilent(log)

    def test_012_static_and_class_methods(self):
        with recorded() as log:
            class fine(gr.sync_block):
                @staticmethod
                def work(input_items, output_items):
                    return 0

                @classmethod
                def start(cls):
                    return True
        self.assertSilent(log)
        with recorded() as log:
            line = here() + 2

            class static_with_self(gr.sync_block):
                @staticmethod
                def work(self, input_items, output_items):
                    return 0
        self.assertWarnsOnce(log, line, "static_with_self.work")

    def test_013_signature_that_cannot_be_inspected(self):
        def decorate(function):
            @functools.wraps(function)
            def wrapper(*args, **kwargs):
                return function(*args[:1], **kwargs)
            return wrapper

        class callable_object:
            def __call__(self, items):
                return 0

        with recorded() as log:
            class opaque(gr.sync_block):
                work = len
                start = functools.partial(bool, 1)
                stop = callable_object()
                forecast = property(lambda self: None)

            class wrapped(gr.sync_block):
                @decorate
                def work(self):
                    return 0

            class not_callable(gr.basic_block):
                general_work = None
                forecast = 3
        self.assertSilent(log)

    def test_014_intermediate_base_class(self):
        with recorded() as log:
            class base(gr.sync_block):
                def __init__(self, name):
                    super().__init__(name, [numpy.float32], [numpy.float32])

                def helper(self):
                    return 1

            class concrete(base):
                def __init__(self):
                    super().__init__("concrete")

                def work(self, input_items, output_items):
                    return 0

            block = concrete()
        self.assertSilent(log)
        self.assertEqual(block.name(), "concrete")

    def test_015_instantiating_a_block_without_work(self):
        class workless(gr.sync_block):
            pass

        with recorded() as log:
            line = here() + 1
            block = workless("w", [numpy.float32], [numpy.float32])
        self.assertWarnsOnce(log, line, "workless defines neither work(self, input_items, output_items)",
                             "gr.sync_block", "the flowgraph will fail when it runs")
        self.assertEqual(block.name(), "w")

    def test_016_instantiation_through_user_constructors(self):
        with recorded() as log:
            class base(gr.basic_block):
                def __init__(self, name):
                    gr.basic_block.__init__(self, name, None, [numpy.float32])

            class middle(base):
                def __init__(self, name):
                    super().__init__(name)
                    self.ready = True

            class workless(middle):
                def __init__(self):
                    super().__init__("w")
        self.assertSilent(log)

        def make():
            return workless()

        with recorded() as log:
            block = make()
        line = inspect.getsourcelines(make)[1] + 1
        self.assertWarnsOnce(log, line, "workless defines neither general_work(",
                             "gr.basic_block")
        self.assertTrue(block.ready)

    def test_017_inherited_mistake_is_reported_once(self):
        with recorded() as log:
            line = here() + 2

            class mistaken(gr.sync_block):
                def work(self, items):
                    return 0

            class derived(mistaken):
                def helper(self):
                    return 1

            class further(derived):
                pass

            block = further("f", [numpy.float32], None)
        self.assertWarnsOnce(log, line, "mistaken.work")
        self.assertEqual(block.name(), "f")

    def test_018_mixin_providing_work(self):
        class work_mixin:
            def work(self, input_items, output_items):
                return 0

        with recorded() as log:
            class mixed(work_mixin, gr.sync_block):
                pass

            class general_too(work_mixin, gr.sync_block):
                def general_work(self, input_items, output_items):
                    return 0

            # both kinds of block among the bases: not checked
            class both(gr.sync_block, gr.basic_block):
                def general_work(self, items):
                    return 0

            blocks = [mixed("m", [numpy.float32], [numpy.float32]),
                      general_too("g", [numpy.float32], [numpy.float32])]
        self.assertSilent(log)
        self.assertEqual(len(blocks), 2)

    def test_019_helper_named_like_the_other_work_method(self):
        with recorded() as log:
            class general(gr.basic_block):
                def work(self, chunk):
                    return chunk

                def general_work(self, input_items, output_items):
                    return 0

            class sync(gr.sync_block):
                def general_work(self, chunk):
                    return chunk

                def work(self, input_items, output_items):
                    return 0
        self.assertSilent(log)

    def test_020_message_only_block(self):
        with recorded() as log:
            class message_only(gr.basic_block):
                def __init__(self):
                    gr.basic_block.__init__(self, "msg", None, None)

            class optional_ports(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, "opt",
                                           gr.py_io_signature(0, 1, [numpy.float32]),
                                           gr.py_io_signature(0, -1, [numpy.float32]))

            blocks = [message_only(), optional_ports(), gr.sync_block("s", [], ())]
        self.assertSilent(log)
        self.assertEqual(len(blocks), 3)

    def test_021_work_the_check_cannot_see(self):
        def work(input_items, output_items):
            return 0

        with recorded() as log:
            class instance_work(gr.sync_block):
                def __init__(self):
                    self.work = work
                    gr.sync_block.__init__(self, "i", [numpy.float32], None)

            class own_handler(gr.sync_block):
                def handle_general_work(self, noutput_items, ninput_items, input_items, output_items):
                    return 0

                def general_work(self, everything):
                    return 0

            blocks = [instance_work(), own_handler("o", [numpy.float32], None)]
        self.assertSilent(log)
        self.assertEqual(len(blocks), 2)

    def test_022_error_filter_makes_the_class_statement_raise(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", gr.BlockDefinitionWarning)
            with self.assertRaisesRegex(gr.BlockDefinitionWarning, "rejected.work"):
                class rejected(gr.sync_block):
                    def work(self, items):
                        return 0
            self.assertNotIn("rejected", locals())

            class workless(gr.sync_block):
                pass

            with self.assertRaisesRegex(gr.BlockDefinitionWarning, "workless defines neither"):
                workless("w", [numpy.float32], None)

            # nothing is left behind: correct classes still work, also
            # under the same name
            class rejected(gr.sync_block):
                def work(self, input_items, output_items):
                    return 0

            block = rejected("r", [numpy.float32], None)
        self.assertEqual(block.name(), "r")

        # and the mistake is reported again where it is made again
        with recorded() as log:
            line = here() + 2

            class rejected(gr.sync_block):
                def work(self, items):
                    return 0
        self.assertWarnsOnce(log, line, "rejected.work")

    def test_023_standard_filters_apply(self):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=gr.BlockDefinitionWarning)

            class ignored(gr.sync_block):
                def work(self):
                    return 0

            ignored("i", [numpy.float32], None)
            gr.sync_block("s", [numpy.float32], None)
        self.assertSilent(log)

    def test_024_user_init_subclass(self):
        registry = {}

        class registered(gr.sync_block):
            def __init_subclass__(cls, key=None, **kwargs):
                super().__init_subclass__(**kwargs)
                registry[key] = cls

        with recorded() as log:
            class good(registered, key="good"):
                def work(self, input_items, output_items):
                    return 0
        self.assertSilent(log)
        self.assertIs(registry["good"], good)

        with recorded() as log:
            line = here() + 2

            class bad(registered, key="bad"):
                def work(self):
                    return 0
        self.assertWarnsOnce(log, line, "bad.work(self)")
        self.assertIs(registry["bad"], bad)

        with self.assertRaises(TypeError):
            class unknown_keyword(gr.sync_block, key="x"):
                pass

    def test_025_classes_created_by_type(self):
        with recorded() as log:
            line = here() + 1
            created = type("created", (gr.sync_block,), {"work": lambda self: 0})
        self.assertWarnsOnce(log, line, "created.work(self)")
        self.assertTrue(issubclass(created, gr.sync_block))

    def test_026_correct_blocks_run_without_warnings(self):
        class double(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "double", [numpy.float32], [numpy.float32])

            def work(self, input_items, output_items):
                output_items[0][:] = 2 * input_items[0]
                return len(output_items[0])

        data = [float(i) for i in range(100)]
        with recorded() as log:
            tb = gr.top_block()
            src = vector_source(data)
            op = double()
            snk = vector_sink()
            tb.connect(src, op, snk)
            tb.run()
        self.assertSilent(log)
        self.assertEqual(snk.data, [2 * x for x in data])
        del tb, src, op, snk

    def test_001_category_and_namespace(self):
        self.assertTrue(issubclass(gr.BlockDefinitionWarning, UserWarning))
        self.assertIs(gr.BlockDefinitionWarning, gr.gateway.BlockDefinitionWarning)
        self.assertIn("BlockDefinitionWarning", dir(gr))
        for name in ("inspect", "warnings", "sys", "gateway_block"):
            self.assertNotIn(name, dir(gr))
        self.assertEqual([name for name in dir(gr) if "definition" in name.lower()],
                         ["BlockDefinitionWarning"])


if __name__ == '__main__':
    gr_unittest.run(test_block_definition_checks)
