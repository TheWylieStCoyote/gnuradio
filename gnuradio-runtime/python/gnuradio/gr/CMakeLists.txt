# Copyright 2012 Free Software Foundation, Inc.
# Copyright 2021 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

########################################################################
include(GrPython)

gr_python_install(
    FILES __init__.py
          adapters.py
          connect_syntax.py
          _version.py
          _timer.py
          _logging_handler.py
          _msg_types.py
          _port_attributes.py
          block_methods.py
          _test_helpers.py
          declared_tags.py
          exceptions.py
          _tag_types.py
          tag_keys.py
          tag_utils.py
          packet_utils.py
          function_blocks.py
          gateway.py
          hier_block2.py
          top_block.py
          pubsub.py
          _deprecation.py
    DESTINATION ${GR_PYTHON_DIR}/gnuradio/gr)

########################################################################
# Handle the unit tests
########################################################################
if(ENABLE_TESTING)
    set(GR_TEST_TARGET_DEPS "")
    set(GR_TEST_LIBRARY_DIRS "")
    set(GR_TEST_PYTHON_DIRS ${PROJECT_BINARY_DIR}/gruel/src/python
                            ${PROJECT_BINARY_DIR}/gnuradio-runtime/python)
    include(GrTest)
    file(GLOB py_qa_test_files "qa_*.py")
    set(py_qa_test_files    qa_adapters.py
                            qa_batched_functions.py
                            qa_block_definition_checks.py
                            qa_block_methods.py
                            qa_block_name.py
                            qa_chain.py
                            qa_combined_blocks.py
                            qa_combined_pmt.py
                            qa_connect_fan.py
                            qa_connect_syntax.py
                            qa_connections.py
                            qa_declared_tags.py
                            qa_deprecated.py
                            qa_docstrings.py
                            qa_edge_equality.py
                            qa_enums.py
                            qa_exception_classes.py
                            qa_flowgraph.py
                            qa_function_blocks.py
                            qa_function_state.py
                            qa_hier_types.py
                            qa_logger.py
                            qa_logging_handler.py
                            qa_matrix_types.py
                            qa_message_array_shapes.py
                            qa_message_classes.py
                            qa_message_ports.py
                            qa_msg_block.py
                            qa_msg_handler.py
                            qa_msg_handler_convert.py
                            qa_msg_handler_types.py
                            qa_msg_output_types.py
                            qa_named_ports.py
                            qa_packet_utils.py
                            qa_parameter_shapes.py
                            qa_pathlike.py
                            qa_per_item.py
                            qa_perf_counters.py
                            qa_port_attributes.py
                            qa_port_info.py
                            qa_ports.py
                            qa_prefs.py
                            qa_publish.py
                            qa_pubsub.py
                            qa_python_logging.py
                            qa_raise_block_errors.py
                            qa_random.py
                            qa_realtime.py
                            qa_record_items.py
                            qa_repr.py
                            qa_reshape_adapters.py
                            qa_run_block.py
                            qa_sys_paths.py
                            qa_tag_helpers.py
                            qa_tag_keys.py
                            qa_tag_utils.py
                            qa_tagged_stream_block.py
                            qa_timer.py
                            qa_top_block_context.py
                            qa_top_block_wait.py
                            qa_vector_type.py
                            qa_version_info.py
                            qa_window_blocks.py
                            qa_work_errors.py
                            # Sadly, this still results in a deadlock due to
                            # GIL / Buffer locking; see
                            # https://github.com/gnuradio/gnuradio/issues/7711
                            # qa_get_first_tag_in_range.py
    )
    # This is a check for whether gr-blocks is enabled
    if(ENABLE_DEFAULT OR ENABLE_GR_BLOCKS)
        list(APPEND py_qa_test_files qa_hier_block2.py qa_uncaught_exception.py)
    else()
        message(
            STATUS
                "gr-blocks not enabled: Disabling hier block and uncaught exception test")
    endif()

    foreach(py_qa_test_file ${py_qa_test_files})
        get_filename_component(py_qa_test_name ${py_qa_test_file} NAME_WE)
        if(CMAKE_CROSSCOMPILING)
            get_filename_component(py_qa_test_file ${py_qa_test_file} NAME)
            gr_add_test(${py_qa_test_name} ${QA_PYTHON_EXECUTABLE} -B ${py_qa_test_file})
        else()
            gr_add_test(${py_qa_test_name} ${QA_PYTHON_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/${py_qa_test_file})
        endif(CMAKE_CROSSCOMPILING)
    endforeach(py_qa_test_file)
endif(ENABLE_TESTING)

add_subdirectory(bindings)
