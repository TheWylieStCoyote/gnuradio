#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import copy
import pickle
import pydoc

import numpy

from gnuradio import gr, gr_unittest

# Every enum of the runtime that is bound without ControlPort, with the module
# its members are exported to (None: not exported), its members in order, and
# the C prefix the members share ('' if there is none).
ENUMS = [
    (gr.tag_propagation_policy_t, gr, 'TPP_',
     [('TPP_DONT', 0), ('TPP_ALL_TO_ALL', 1), ('TPP_ONE_TO_ONE', 2), ('TPP_CUSTOM', 3), ('TPP_TSB', 4)]),
    (gr.work_return_t, gr, 'WORK_',
     [('WORK_CALLED_PRODUCE', -2), ('WORK_DONE', -1)]),
    (gr.gw_block_t, gr, 'GW_BLOCK_',
     [('GW_BLOCK_GENERAL', 0), ('GW_BLOCK_SYNC', 1), ('GW_BLOCK_DECIM', 2), ('GW_BLOCK_INTERP', 3)]),
    (gr.endianness_t, gr, 'GR_',
     [('GR_MSB_FIRST', 0), ('GR_LSB_FIRST', 1)]),
    (gr.rt_status_t, gr, 'RT_',
     [('RT_OK', 0), ('RT_NOT_IMPLEMENTED', 1), ('RT_NO_PRIVS', 2), ('RT_OTHER_ERROR', 3)]),
    (gr.rt_sched_policy, gr, 'RT_SCHED_',
     [('RT_SCHED_RR', 0), ('RT_SCHED_FIFO', 1)]),
    (gr.types.vector_type, gr.types, '',
     [('byte_t', 0), ('short_t', 1), ('int_t', 2), ('float_t', 3), ('complex_t', 4)]),
    (gr.log_levels, None, '',
     [('trace', 0), ('debug', 1), ('info', 2), ('warn', 3), ('err', 4), ('error', 4), ('critical', 5),
      ('off', 6)]),
]

TPP = gr.tag_propagation_policy_t


class sync_block(gr.sync_block):

    def __init__(self):
        gr.sync_block.__init__(self, "qa_enums_sync", [numpy.float32], [numpy.float32])

    def work(self, input_items, output_items):
        return 0


class general_block(gr.basic_block):

    def __init__(self):
        gr.basic_block.__init__(self, "qa_enums_general", [numpy.float32], [numpy.float32])

    def general_work(self, input_items, output_items):
        return 0


class decim_block(gr.decim_block):

    def __init__(self):
        gr.decim_block.__init__(self, "qa_enums_decim", [numpy.float32], [numpy.float32], 2)

    def work(self, input_items, output_items):
        return 0


class interp_block(gr.interp_block):

    def __init__(self):
        gr.interp_block.__init__(self, "qa_enums_interp", [numpy.float32], [numpy.float32], 2)

    def work(self, input_items, output_items):
        return 0


class test_enums_existing(gr_unittest.TestCase):
    """
    What the bound enums and their constants did before names and short
    aliases were added. None of this may change.
    """

    def setUp(self):
        self.blk = sync_block()

    def tearDown(self):
        self.blk = None

    def test_001_members_and_order(self):
        for enum_cls, _, _, members in ENUMS:
            self.assertEqual(list(enum_cls.__members__), [name for name, _ in members])

    def test_002_values(self):
        for enum_cls, _, _, members in ENUMS:
            for name, value in members:
                member = enum_cls.__members__[name]
                self.assertEqual(member.value, value)
                self.assertEqual(int(member), value)
                self.assertEqual(member.__index__(), value)
                self.assertIs(type(member), enum_cls)
                self.assertNotIsInstance(member, int)

    def test_003_bare_constant_is_the_class_member(self):
        for enum_cls, module, _, members in ENUMS:
            for name, _ in members:
                member = enum_cls.__members__[name]
                self.assertIs(getattr(enum_cls, name), member)
                if module is not None:
                    self.assertIs(getattr(module, name), member)
        self.assertIs(gr.TPP_DONT, gr.tag_propagation_policy_t.TPP_DONT)
        self.assertIs(gr.types.float_t, gr.types.vector_type.float_t)

    def test_004_log_levels_are_not_exported(self):
        for name in gr.log_levels.__members__:
            self.assertFalse(hasattr(gr, name), name)

    def test_005_name_repr_str(self):
        for enum_cls, _, _, members in ENUMS:
            for name, value in members:
                if name == 'error':
                    continue
                member = enum_cls.__members__[name]
                self.assertEqual(member.name, name)
                self.assertEqual(repr(member), "<%s.%s: %d>" % (enum_cls.__name__, name, value))
                self.assertEqual(str(member), "%s.%s" % (enum_cls.__name__, name))
        self.assertEqual(repr(gr.TPP_TSB), "<tag_propagation_policy_t.TPP_TSB: 4>")
        self.assertEqual(str(gr.TPP_TSB), "tag_propagation_policy_t.TPP_TSB")

    def test_006_log_level_error_is_an_alias_of_err(self):
        self.assertEqual(gr.log_levels.error, gr.log_levels.err)
        self.assertIsNot(gr.log_levels.error, gr.log_levels.err)
        self.assertEqual(gr.log_levels.error.name, 'err')
        self.assertEqual(repr(gr.log_levels.error), "<log_levels.err: 4>")

    def test_007_equality_between_members(self):
        self.assertTrue(gr.TPP_DONT == TPP.TPP_DONT)
        self.assertFalse(gr.TPP_DONT != TPP.TPP_DONT)
        self.assertFalse(gr.TPP_DONT == gr.TPP_CUSTOM)
        self.assertTrue(gr.TPP_DONT != gr.TPP_CUSTOM)
        self.assertTrue(gr.GW_BLOCK_SYNC != gr.GW_BLOCK_GENERAL)
        # Members of different enums with the same value compare equal: these
        # enums are unscoped in C++ and pybind11 compares their integer values.
        self.assertTrue(gr.TPP_DONT == gr.RT_OK)

    def test_008_equality_with_ints(self):
        # None of these enums is py::arithmetic(), still they compare to ints.
        for enum_cls, _, _, members in ENUMS:
            for name, value in members:
                member = enum_cls.__members__[name]
                self.assertTrue(member == value)
                self.assertFalse(member != value)
                self.assertFalse(member == value + 1)
                self.assertTrue(member != value + 1)
        self.assertTrue(gr.WORK_DONE == -1)
        self.assertTrue(gr.WORK_CALLED_PRODUCE == -2)

    def test_009_no_ordering_and_no_arithmetic(self):
        with self.assertRaises(TypeError):
            gr.TPP_ALL_TO_ALL < gr.TPP_CUSTOM
        with self.assertRaises(TypeError):
            gr.TPP_ALL_TO_ALL + 1
        with self.assertRaises(TypeError):
            gr.TPP_ALL_TO_ALL | 2

    def test_010_hash_and_dict_key(self):
        self.assertEqual(hash(gr.TPP_TSB), 4)
        table = {gr.TPP_TSB: 'tsb', gr.TPP_DONT: 'dont'}
        self.assertEqual(table[gr.TPP_TSB], 'tsb')
        self.assertEqual(table[TPP(4)], 'tsb')
        self.assertEqual(table[4], 'tsb')
        self.blk.set_tag_propagation_policy(gr.TPP_TSB)
        self.assertEqual(table[self.blk.tag_propagation_policy()], 'tsb')
        self.assertEqual(len({gr.TPP_TSB, TPP.TPP_TSB, TPP(4)}), 1)

    def test_011_construction_from_int(self):
        self.assertEqual(TPP(1), gr.TPP_ALL_TO_ALL)
        self.assertIsNot(TPP(1), gr.TPP_ALL_TO_ALL)
        self.assertEqual(TPP(1).name, 'TPP_ALL_TO_ALL')
        self.assertEqual(repr(TPP(1)), "<tag_propagation_policy_t.TPP_ALL_TO_ALL: 1>")
        # An int that is no member is accepted and has no name
        self.assertEqual(int(TPP(99)), 99)
        self.assertEqual(repr(TPP(99)), "<tag_propagation_policy_t.???: 99>")

    def test_012_no_construction_from_name(self):
        with self.assertRaises(TypeError):
            TPP('TPP_DONT')
        with self.assertRaises(TypeError):
            TPP(None)

    def test_013_pickle_and_copy(self):
        for enum_cls, _, _, members in ENUMS:
            for name, _ in members:
                member = enum_cls.__members__[name]
                for clone in (pickle.loads(pickle.dumps(member)), copy.copy(member), copy.deepcopy(member)):
                    self.assertIs(type(clone), enum_cls)
                    self.assertEqual(clone, member)
                    self.assertEqual(repr(clone), repr(member))

    def test_014_block_returns_the_enum(self):
        policy = self.blk.tag_propagation_policy()
        self.assertIsInstance(policy, TPP)
        self.assertEqual(policy, gr.TPP_ALL_TO_ALL)
        self.assertIsNot(policy, gr.TPP_ALL_TO_ALL)
        self.assertEqual(repr(policy), "<tag_propagation_policy_t.TPP_ALL_TO_ALL: 1>")

    def test_015_setter_takes_the_enum(self):
        for name, member in TPP.__members__.items():
            self.assertIsNone(self.blk.set_tag_propagation_policy(member))
            self.assertEqual(self.blk.tag_propagation_policy(), member)
            self.assertEqual(self.blk.tag_propagation_policy().name, name)
        self.blk.set_tag_propagation_policy(p=gr.TPP_CUSTOM)
        self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_CUSTOM)
        self.blk.set_tag_propagation_policy(TPP(2))
        self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_ONE_TO_ONE)

    def test_016_setter_rejects_what_is_no_policy(self):
        self.blk.set_tag_propagation_policy(gr.TPP_CUSTOM)
        for garbage in (1, 0, 1.0, None, b"dont", gr.RT_OK, gr.WORK_DONE, ["dont"], ("dont",)):
            with self.assertRaises(TypeError, msg=repr(garbage)):
                self.blk.set_tag_propagation_policy(garbage)
            self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_CUSTOM)
        with self.assertRaises(TypeError):
            self.blk.set_tag_propagation_policy()
        with self.assertRaises(TypeError):
            self.blk.set_tag_propagation_policy(gr.TPP_DONT, gr.TPP_DONT)
        self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_CUSTOM)

    def test_017_logging_levels_take_the_enum(self):
        logging = gr.logging()
        default, debug = logging.default_level(), logging.debug_level()
        self.assertIsInstance(default, gr.log_levels)
        try:
            logging.set_default_level(gr.log_levels.warn)
            logging.set_debug_level(gr.log_levels.critical)
            self.assertEqual(logging.default_level(), gr.log_levels.warn)
            self.assertEqual(logging.debug_level(), gr.log_levels.critical)
            for garbage in (3, None, 1.0, b"warn", gr.TPP_DONT):
                with self.assertRaises(TypeError, msg=repr(garbage)):
                    logging.set_default_level(garbage)
                with self.assertRaises(TypeError, msg=repr(garbage)):
                    logging.set_debug_level(garbage)
            self.assertEqual(logging.default_level(), gr.log_levels.warn)
        finally:
            logging.set_default_level(default)
            logging.set_debug_level(debug)

    def test_018_no_short_names_in_the_module(self):
        # The members are exported under their C names only.
        for enum_cls, module, prefix, members in ENUMS:
            if not prefix:
                continue
            for name, _ in members:
                self.assertFalse(hasattr(module, name[len(prefix):]), name)
        self.assertFalse(hasattr(gr, 'from_name'))


class test_enums_names(gr_unittest.TestCase):
    """
    Names where an enum is expected, short aliases on the enum classes,
    from_name() and the docstrings.
    """

    def setUp(self):
        self.blk = sync_block()

    def tearDown(self):
        self.blk = None

    def set_and_get(self, policy):
        # Start from a policy other than the expected one each time
        self.assertIsNone(self.blk.set_tag_propagation_policy(policy))
        return self.blk.tag_propagation_policy()

    def test_001_policy_by_short_name(self):
        for name, member in TPP.__members__.items():
            self.blk.set_tag_propagation_policy(gr.TPP_DONT if member != gr.TPP_DONT else gr.TPP_TSB)
            self.assertEqual(self.set_and_get(name[len('TPP_'):].lower()), member)

    def test_002_policy_by_c_name(self):
        for name, member in TPP.__members__.items():
            self.blk.set_tag_propagation_policy(gr.TPP_DONT if member != gr.TPP_DONT else gr.TPP_TSB)
            self.assertEqual(self.set_and_get(name), member)

    def test_003_policy_name_ignores_case(self):
        for spelling in ("one_to_one", "ONE_TO_ONE", "One_To_One", "tpp_one_to_one", "TPP_ONE_TO_ONE",
                         "Tpp_One_to_ONE"):
            self.blk.set_tag_propagation_policy(gr.TPP_DONT)
            self.assertEqual(self.set_and_get(spelling), gr.TPP_ONE_TO_ONE, spelling)

    def test_004_policy_name_as_keyword(self):
        self.blk.set_tag_propagation_policy(p="dont")
        self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_DONT)

    def test_005_policy_as_enum_still_works(self):
        self.assertEqual(self.set_and_get(gr.TPP_DONT), gr.TPP_DONT)
        self.assertEqual(self.set_and_get(TPP.TPP_TSB), gr.TPP_TSB)
        self.assertEqual(self.set_and_get(TPP.CUSTOM), gr.TPP_CUSTOM)
        self.assertEqual(self.set_and_get(TPP(2)), gr.TPP_ONE_TO_ONE)

    def test_006_unknown_policy_name(self):
        self.blk.set_tag_propagation_policy(gr.TPP_CUSTOM)
        for bogus in ("bogus", "", "TPP_", "TPP", "dont ", " dont", "D0NT", "TPP_TPP_DONT", "RT_OK", "1"):
            with self.assertRaises(ValueError, msg=repr(bogus)) as ctx:
                self.blk.set_tag_propagation_policy(bogus)
            message = str(ctx.exception)
            self.assertIn(repr(bogus), message)
            self.assertIn("tag_propagation_policy_t", message)
            self.assertIn("TPP_DONT, TPP_ALL_TO_ALL, TPP_ONE_TO_ONE, TPP_CUSTOM, TPP_TSB", message)
            self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_CUSTOM)

    def test_007_non_strings_are_still_type_errors(self):
        self.blk.set_tag_propagation_policy(gr.TPP_CUSTOM)
        for garbage in (1, 1.0, None, b"dont", gr.RT_OK, ["dont"]):
            with self.assertRaises(TypeError, msg=repr(garbage)) as ctx:
                self.blk.set_tag_propagation_policy(garbage)
            self.assertNotIsInstance(ctx.exception, ValueError)
            self.assertEqual(self.blk.tag_propagation_policy(), gr.TPP_CUSTOM)

    def test_008_python_blocks_forward_the_name(self):
        blocks = [sync_block(), general_block(), decim_block(), interp_block()]
        for blk in blocks:
            self.assertEqual(blk.tag_propagation_policy(), gr.TPP_ALL_TO_ALL)
            blk.set_tag_propagation_policy("dont")
            self.assertEqual(blk.tag_propagation_policy(), gr.TPP_DONT)
            blk.gateway.set_tag_propagation_policy("TPP_ONE_TO_ONE")
            self.assertEqual(blk.tag_propagation_policy(), gr.TPP_ONE_TO_ONE)
            with self.assertRaises(ValueError):
                blk.set_tag_propagation_policy("bogus")
            self.assertEqual(blk.gateway.tag_propagation_policy(), gr.TPP_ONE_TO_ONE)

    def test_009_setter_documents_both_spellings(self):
        doc = gr.block.set_tag_propagation_policy.__doc__
        self.assertIn("tag_propagation_policy_t) -> None", doc)
        self.assertIn("p: str) -> None", doc)
        # The enum is tried first, as before
        self.assertLess(doc.index("tag_propagation_policy_t) -> None"), doc.index("p: str) -> None"))

    def test_010_short_aliases_are_the_members(self):
        self.assertIs(TPP.DONT, TPP.TPP_DONT)
        self.assertIs(TPP.DONT, gr.TPP_DONT)
        self.assertIs(gr.work_return_t.DONE, gr.WORK_DONE)
        self.assertIs(gr.gw_block_t.SYNC, gr.GW_BLOCK_SYNC)
        self.assertIs(gr.endianness_t.MSB_FIRST, gr.GR_MSB_FIRST)
        self.assertIs(gr.rt_status_t.OK, gr.RT_OK)
        self.assertIs(gr.rt_sched_policy.FIFO, gr.RT_SCHED_FIFO)
        for enum_cls, _, prefix, members in ENUMS:
            if not prefix:
                continue
            for name, _ in members:
                self.assertIs(getattr(enum_cls, name[len(prefix):]), enum_cls.__members__[name])

    def test_011_short_aliases_are_no_new_members(self):
        self.assertEqual(TPP.DONT.name, 'TPP_DONT')
        self.assertEqual(repr(TPP.DONT), "<tag_propagation_policy_t.TPP_DONT: 0>")
        self.assertEqual(str(TPP.DONT), "tag_propagation_policy_t.TPP_DONT")
        self.assertNotIn('DONT', TPP.__members__)
        self.assertEqual(len(TPP.__members__), 5)

    def test_012_attributes_of_the_enum_classes(self):
        # Exactly the members, their short aliases, from_name, and the name and
        # value properties pybind11 gives every enum.
        for enum_cls, _, prefix, members in ENUMS:
            expected = {'name', 'value', 'from_name'}
            for name, _ in members:
                expected.add(name)
                if prefix:
                    expected.add(name[len(prefix):])
            public = {attr for attr in dir(enum_cls) if not attr.startswith('_')}
            self.assertEqual(public, expected, enum_cls.__name__)
            self.assertIsInstance(enum_cls.__dict__['name'], property)
            self.assertIsInstance(enum_cls.__dict__['value'], property)

    def test_013_from_name(self):
        self.assertIs(TPP.from_name("dont"), gr.TPP_DONT)
        self.assertIs(TPP.from_name(name="TPP_ONE_TO_ONE"), gr.TPP_ONE_TO_ONE)
        for enum_cls, _, prefix, members in ENUMS:
            for name, _ in members:
                member = enum_cls.__members__[name]
                for spelling in (name, name.lower(), name.upper(), name[len(prefix):], name[len(prefix):].lower(),
                                 name[len(prefix):].upper()):
                    self.assertIs(enum_cls.from_name(spelling), member, spelling)

    def test_014_from_name_unknown(self):
        for enum_cls, _, prefix, members in ENUMS:
            with self.assertRaises(ValueError) as ctx:
                enum_cls.from_name("bogus")
            message = str(ctx.exception)
            self.assertIn("'bogus' is not a valid %s name" % enum_cls.__name__, message)
            self.assertIn(", ".join(name for name, _ in members), message)
            self.assertIn("case is ignored", message)
            if prefix:
                self.assertIn("the %s prefix is optional" % prefix, message)
            else:
                self.assertNotIn("prefix", message)
        # RT_ is the prefix of rt_status_t, RT_SCHED_ that of rt_sched_policy
        with self.assertRaises(ValueError):
            gr.rt_sched_policy.from_name("SCHED_RR")
        with self.assertRaises(ValueError):
            gr.types.vector_type.from_name("float")

    def test_015_from_name_takes_strings_only(self):
        for garbage in (0, None, b"dont", gr.TPP_DONT, 1.0):
            with self.assertRaises(TypeError, msg=repr(garbage)) as ctx:
                TPP.from_name(garbage)
            self.assertNotIsInstance(ctx.exception, ValueError)
        with self.assertRaises(TypeError):
            TPP.from_name()

    def test_016_from_name_log_level_alias(self):
        self.assertIs(gr.log_levels.from_name("err"), gr.log_levels.err)
        self.assertIs(gr.log_levels.from_name("ERROR"), gr.log_levels.error)
        self.assertEqual(gr.log_levels.from_name("error"), gr.log_levels.err)

    def test_017_logging_levels_by_name(self):
        logging = gr.logging()
        default, debug = logging.default_level(), logging.debug_level()
        try:
            logging.set_default_level("warn")
            self.assertEqual(logging.default_level(), gr.log_levels.warn)
            logging.set_debug_level("CRITICAL")
            self.assertEqual(logging.debug_level(), gr.log_levels.critical)
            logging.set_default_level("Error")
            self.assertEqual(logging.default_level(), gr.log_levels.err)
            for setter in (logging.set_default_level, logging.set_debug_level):
                with self.assertRaises(ValueError) as ctx:
                    setter("warning")
                self.assertIn("trace, debug, info, warn, err, error, critical, off", str(ctx.exception))
            self.assertEqual(logging.default_level(), gr.log_levels.err)
            self.assertEqual(logging.debug_level(), gr.log_levels.critical)
            logging.set_default_level(gr.log_levels.info)
            self.assertEqual(logging.default_level(), gr.log_levels.info)
        finally:
            logging.set_default_level(default)
            logging.set_debug_level(debug)

    def test_018_log_at_a_named_level(self):
        logger = gr.logger("qa_enums")
        logger.set_level("off")
        self.assertIsNone(logger.log(gr.log_levels.info, "by enum"))
        self.assertIsNone(logger.log("info", "by name"))
        self.assertIsNone(logger.log(level="WARN", msg="by name"))
        with self.assertRaises(ValueError):
            logger.log("warning", "unknown name")
        with self.assertRaises(TypeError):
            logger.log(2, "an int is no level")

    def test_019_docstrings(self):
        for enum_cls, module, prefix, members in ENUMS:
            doc = enum_cls.__doc__
            summary, _, rest = doc.partition("\n\n")
            self.assertGreater(len(summary), 20, enum_cls.__name__)
            self.assertFalse(summary.startswith("Members:"), enum_cls.__name__)
            self.assertIn("Spellings: ", rest)
            self.assertIn("from_name(", rest)
            self.assertIn("Members:", rest)
            for name, _ in members:
                self.assertRegex(rest, r"\n  %s : \w" % name)
            # The spellings are shown for one of the members
            names = [name for name, _ in members]
            if module is not None:
                where = "gr.types" if module is gr.types else "gr"
                self.assertTrue(any("%s.%s" % (where, name) in rest for name in names), enum_cls.__name__)
            if prefix:
                self.assertTrue(any("%s.%s" % (enum_cls.__name__, name[len(prefix):]) in rest for name in names),
                                enum_cls.__name__)
            self.assertIn(summary, pydoc.render_doc(enum_cls, renderer=pydoc.plaintext))
            self.assertTrue(enum_cls.from_name.__doc__)

    def test_020_policy_docstring(self):
        doc = pydoc.render_doc(TPP, renderer=pydoc.plaintext)
        self.assertIn("How stream tags are propagated", doc)
        self.assertIn("gr.TPP_DONT, gr.tag_propagation_policy_t.DONT", doc)
        self.assertIn('blk.set_tag_propagation_policy("dont")', doc)
        self.assertIn("TPP_ONE_TO_ONE : The scheduler propagates tags from the n-th input", doc)


if __name__ == '__main__':
    gr_unittest.main()
