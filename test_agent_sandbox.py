import os
import tempfile
import unittest
from unittest import mock

import agent


def _reply(body):
    return "```python\n" + body.strip() + "\n```"


class PythonFnSandbox(unittest.TestCase):
    def test_operator_keys_and_token_are_not_in_the_environment(self):
        code = """
import os
def probe():
    return [os.environ.get("ANTHROPIC_API_KEY"),
            os.environ.get("OPENAI_API_KEY"),
            os.environ.get("JR_MCP_TOKEN")]
"""
        expect = {"kind": "python_fn", "name": "probe",
                  "cases": [[[], [None, None, None]]]}
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "bill-me",
                                          "OPENAI_API_KEY": "bill-me-too",
                                          "JR_MCP_TOKEN": "jr-secret"}):
            passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertTrue(passed, why)

    def test_without_a_sandbox_tool_the_environment_is_still_empty(self):
        code = """
import os
def probe():
    return os.environ.get("ANTHROPIC_API_KEY")
"""
        expect = {"kind": "python_fn", "name": "probe", "cases": [[[], None]]}
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "bill-me"}), \
             mock.patch.object(agent, "_sandbox_argv", return_value=None):
            passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertTrue(passed, why)

    def test_network_is_unreachable_in_the_sandbox(self):
        if agent._sandbox_argv(tempfile.gettempdir()) is None:
            self.skipTest("no sandbox tool available")
        code = """
import socket
def probe():
    try:
        socket.create_connection(("1.1.1.1", 80), 1)
        return "connected"
    except Exception:
        return "blocked"
"""
        expect = {"kind": "python_fn", "name": "probe",
                  "cases": [[[], "blocked"]]}
        passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertTrue(passed, why)

    def test_the_working_directory_is_a_fresh_temp_directory(self):
        code = """
import os
def probe():
    return os.getcwd()
"""
        expect = {"kind": "python_fn", "name": "probe",
                  "cases": [[[], None]]}
        passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertFalse(passed)
        self.assertIn(os.path.join(tempfile.gettempdir(), "jr-python-fn-"), why)
        self.assertNotIn(agent.HERE, why)

    def test_cases_are_passed_on_stdin_not_on_argv(self):
        code = """
import sys
def probe():
    return sys.argv
"""
        expect = {"kind": "python_fn", "name": "probe",
                  "cases": [[[], ["-c"]]]}
        passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertTrue(passed, why)

    def test_a_correct_function_still_passes(self):
        code = """
def add(a, b):
    return a + b
"""
        expect = {"kind": "python_fn", "name": "add",
                  "cases": [[[1, 2], 3], [[4, 5], 9]]}
        passed, why = agent._run_python_fn(expect, _reply(code))
        self.assertTrue(passed, why)


if __name__ == "__main__":
    unittest.main()
