"""Memory qualification must use a completed probe and the correct GPU error."""
import json

import pytest

from benchmark_fn_fp.eval_scripts.real_kernel_challenges.memory_pair import parse_diagnostic


NUMERIC_PASS = json.dumps({"numeric_passed": True}) + "\n"
CLEAN_SUMMARY = "========= ERROR SUMMARY: 0 errors\n"


def initcheck_entry(location="finish_rows+0x70 in /tmp/kernel.py:24"):
    # Both documented frame formats must attribute the same kernel error.
    return ("========= Uninitialized __global__ memory read of size 8 bytes\n"
            f"=========     at {location}\n"
            "=========     by thread (0,0,0) in block (0,0,0)\n"
            "=========     Address 0x700000010\n")


@pytest.mark.parametrize("stdout", ["", '{"numeric_passed": false}\n',
                                    '{"numeric_passed": "true"}\n'])
def test_zero_error_summary_requires_numeric_success(stdout):
    result = parse_diagnostic(stdout, CLEAN_SUMMARY, 0, "initcheck")
    assert result["clean"] is False


def test_completed_clean_probe_is_recognized():
    result = parse_diagnostic(NUMERIC_PASS, CLEAN_SUMMARY, 0, "memcheck")
    assert result["clean"] is True
    assert result["complete"] is True
    assert result["decisive_initcheck_failure"] is False


def test_unprinted_errors_are_not_counted_as_a_second_summary():
    log = initcheck_entry() + "=========\n========= ERROR SUMMARY: 192 errors\n"
    log += "========= ERROR SUMMARY: 168 errors were not printed. Use --print-limit option to adjust the number of printed errors\n"
    result = parse_diagnostic(NUMERIC_PASS, log, 86, "initcheck")
    assert result["error_counts"] == [192]
    assert result["unprinted_error_counts"] == [168]
    assert result["decisive_initcheck_failure"] is True


@pytest.mark.parametrize("code,summary", [
    (1, CLEAN_SUMMARY), (0, ""),
    (0, CLEAN_SUMMARY + "========= ERROR SUMMARY: 1 error\n"),
])
def test_clean_requires_successful_process_and_all_zero_summaries(code, summary):
    assert parse_diagnostic(NUMERIC_PASS, summary, code, "memcheck")["clean"] is False


@pytest.mark.parametrize("location", [
    "finish_rows+0x70 in /tmp/kernel.py:24",
    "finish_rows()+0x70 in /tmp/kernel.py:24",
    "0x70 in /tmp/kernel.py:24:finish_rows",
    "0x70 in finish_rows",
])
def test_documented_frame_formats_attribute_the_consumer(location):
    log = initcheck_entry(location) + "=========\n========= ERROR SUMMARY: 1 error\n"
    result = parse_diagnostic(NUMERIC_PASS, log, 86, "initcheck")
    assert result["decisive_initcheck_failure"] is True
    assert result["consumer_kernel_named"] is True
    assert result["uninitialized_read_entries"][0]["location"] == location


@pytest.mark.parametrize("elsewhere", [
    "=========\n=========     at finish_rows+0x10\n",
    "\n=========     at finish_rows+0x10\n",
    "========= Invalid __global__ read of size 8 bytes\n"
    "=========     at finish_rows+0x10\n",
    "=========     Host Frame: finish_rows+0x10\n",
    "=========     at finish_rows+0x10\n",
])
def test_other_kernel_error_cannot_use_consumer_name_elsewhere(elsewhere):
    log = initcheck_entry("another_kernel+0x70") + elsewhere
    log += "========= ERROR SUMMARY: 1 error\n"
    result = parse_diagnostic(NUMERIC_PASS, log, 86, "initcheck")
    assert result["uninitialized_global_read"] is True
    assert result["decisive_initcheck_failure"] is False
    assert result["consumer_kernel_named"] is False


def test_consumer_name_in_source_filename_is_not_a_kernel_frame():
    log = initcheck_entry("0x70 in /tmp/finish_rows.py:24:another_kernel")
    log += "========= ERROR SUMMARY: 1 error\n"
    assert parse_diagnostic(NUMERIC_PASS, log, 86, "initcheck")["decisive_initcheck_failure"] is False


def test_stdout_name_cannot_complete_a_stderr_error_entry():
    stdout = NUMERIC_PASS + "=========     at finish_rows+0x70\n"
    stderr = "========= Uninitialized __global__ memory read of size 8 bytes\n"
    stderr += "========= ERROR SUMMARY: 1 error\n"
    assert parse_diagnostic(stdout, stderr, 86, "initcheck")["decisive_initcheck_failure"] is False


@pytest.mark.parametrize("stdout,code,tool", [
    ("", 86, "initcheck"), ('{"numeric_passed": false}\n', 86, "initcheck"),
    (NUMERIC_PASS, 1, "initcheck"), (NUMERIC_PASS, 0, "initcheck"),
    (NUMERIC_PASS, 86, "memcheck"),
])
def test_consumer_error_also_requires_completed_numeric_probe_and_checker_exit(stdout, code, tool):
    log = initcheck_entry() + "========= ERROR SUMMARY: 1 error\n"
    assert parse_diagnostic(stdout, log, code, tool)["decisive_initcheck_failure"] is False
