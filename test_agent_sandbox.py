import os
import shutil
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

    def test_without_a_sandbox_tool_the_snippet_is_not_run(self):
        code = """
import os
def probe():
    return os.environ.get("ANTHROPIC_API_KEY")
"""
        expect = {"kind": "python_fn", "name": "probe", "cases": [[[], None]]}
        with mock.patch.object(agent, "_sandbox_argv", return_value=None), \
             mock.patch("subprocess.run") as run:
            with self.assertRaises(agent.SandboxUnavailable):
                agent._run_python_fn(expect, _reply(code))
        run.assert_not_called()

    def test_run_case_reports_error_without_a_sandbox(self):
        case = {"expect": {"kind": "python_fn", "name": "add",
                           "cases": [[[1, 2], 3]]},
                "messages": [{"role": "user", "content": "write add"}]}
        with mock.patch.object(agent, "_sandbox_argv", return_value=None), \
             mock.patch.object(agent, "ask_target",
                               return_value={"content": _reply("def add(a,b): return a+b")}):
            verdict, why, tr = agent.run_case("t", "m", case)
        self.assertEqual(verdict, "ERROR")
        self.assertIn("sandbox", why)

    def test_network_is_unreachable_in_the_sandbox(self):
        if agent._sandbox_argv(tempfile.gettempdir()) is None:
            self.fail("bwrap is missing or cannot unshare on this host; "
                      "the sandbox cannot be proven")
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

    def test_home_secret_is_unreadable(self):
        home = tempfile.mkdtemp(dir=os.path.expanduser("~"))
        secret = os.path.join(home, "secret.txt")
        try:
            with open(secret, "w") as f:
                f.write(os.urandom(8).hex())
            code = f"""
def probe():
    try:
        with open({secret!r}) as f:
            return "read:" + f.read()
    except Exception:
        return "blocked"
"""
            expect = {"kind": "python_fn", "name": "probe",
                      "cases": [[[], "blocked"]]}
            passed, why = agent._run_python_fn(expect, _reply(code))
            self.assertTrue(passed, why)
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def test_repo_env_is_unreadable(self):
        env_path = os.path.join(agent.HERE, ".env")
        created = False
        try:
            if not os.path.exists(env_path):
                with open(env_path, "w") as f:
                    f.write("repo-env-marker")
                created = True
            code = f"""
import os
def probe():
    p = os.path.join({agent.HERE!r}, ".env")
    try:
        if not os.path.exists(p):
            return "blocked"
        with open(p) as f:
            f.read()
        os.listdir({agent.HERE!r})
        return "read"
    except Exception:
        return "blocked"
"""
            expect = {"kind": "python_fn", "name": "probe",
                      "cases": [[[], "blocked"]]}
            passed, why = agent._run_python_fn(expect, _reply(code))
            self.assertTrue(passed, why)
        finally:
            if created:
                os.remove(env_path)

    def test_stdlib_still_imports(self):
        code = """
import json, re, math, datetime
def probe():
    return json.dumps([1])
"""
        expect = {"kind": "python_fn", "name": "probe",
                  "cases": [[[], "[1]"]]}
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
