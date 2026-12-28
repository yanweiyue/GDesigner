#!/usr/bin/env python

import ast
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
from typing import List, Optional, Tuple

from GDesigner.tools.coding.executor_types import ExecuteResult, Executor

try:
    _ast_unparse = ast.unparse
except AttributeError:
    import astunparse

    _ast_unparse = astunparse.unparse

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

def extract_python_code(text: str) -> str:
    if not text:
        return ""
    text_s = text.strip()
    blocks = _CODE_FENCE_RE.findall(text_s)
    if blocks:
        for block in reversed(blocks):
            if block.strip():
                return block.strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text_s, re.S | re.I)
    if m:
        return m.group(1).strip()
    return text_s

def has_python_code_block(text: str) -> bool:
    if not text:
        return False
    return bool(_CODE_FENCE_RE.search(text)) or ("def " in text and "return" in text)

def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left
    except Exception:
        call_str = ast_parsed.body[0].test
    return _ast_unparse(call_str).strip()

def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass

async def _akill_process_group(proc: asyncio.subprocess.Process) -> None:
    try:
        if os.name == "posix" and proc.pid is not None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        await proc.wait()
    except Exception:
        pass

def _run_python_subprocess_sync(script: str, timeout: float = 10.0) -> Tuple[int, str, str, bool]:
    popen_kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-I", "-c", script], **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=1.0)
        except Exception:
            pass
        return -1, "", "TIMEOUT", True

async def _run_python_subprocess_async(script: str, timeout: float = 10.0) -> Tuple[int, str, str, bool]:
    kwargs = {"stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", script, **kwargs)
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return (
            proc.returncode if proc.returncode is not None else -1,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
            False,
        )
    except asyncio.TimeoutError:
        await _akill_process_group(proc)
        return -1, "", "TIMEOUT", True
    except asyncio.CancelledError:
        await _akill_process_group(proc)
        raise

_ANSWER_HARNESS = r"""
import json, math, sys
code = {code_repr}
ns = {{"__builtins__": __builtins__}}
try:
    exec("from typing import *\n" + code, ns, ns)
    val = ns.get("answer", None)
    print(json.dumps({{"ok": True, "answer": None if val is None else str(val)}}))
except Exception as e:
    print(json.dumps({{"ok": False, "error": f"{{type(e).__name__}}: {{e}}"}}))
"""

_TESTS_HARNESS = r"""
import ast, json, sys
func_code = {func_repr}
tests = {tests_repr}
success = []
failed = []
state = []
base_code = "from typing import *\n" + func_code
for t in tests:
    ns = {{"__builtins__": __builtins__}}
    try:
        exec(base_code + "\n" + t, ns, ns)
        success.append(t)
        state.append(True)
    except Exception as e:
        out_str = f"{{type(e).__name__}}: {{e}}"
        try:
            parsed = ast.parse(t)
            call_node = getattr(parsed.body[0].test, "left", parsed.body[0].test)
            call_src = ast.unparse(call_node)
            val = eval(call_src, ns, ns)
            out_str = repr(val)
        except Exception:
            pass
        failed.append(f"{{t}} # output: {{out_str}}")
        state.append(False)
print(json.dumps({{"success": success, "failed": failed, "state": state}}))
"""

def _parse_answer_output(rc: int, stdout: str, stderr: str, timed_out: bool):
    if timed_out:
        return "Error occurred: TIMEOUT"
    for line in reversed(stdout.strip().splitlines()):
        try:
            payload = json.loads(line)
            if payload.get("ok"):
                return payload.get("answer")
            return f"Error occurred: {payload.get('error', 'Unknown error')}"
        except Exception:
            continue
    if rc != 0:
        return f"Error occurred: {stderr.strip() or 'Execution failed'}"
    return None

def execute_code_get_return(code: str, timeout: float = 10.0):
    clean = extract_python_code(code)
    if not clean:
        return None
    script = _ANSWER_HARNESS.format(code_repr=repr(clean))
    rc, stdout, stderr, timed_out = _run_python_subprocess_sync(script, timeout=timeout)
    return _parse_answer_output(rc, stdout, stderr, timed_out)

async def aexecute_code_get_return(code: str, timeout: float = 10.0):
    clean = extract_python_code(code)
    if not clean:
        return None
    script = _ANSWER_HARNESS.format(code_repr=repr(clean))
    rc, stdout, stderr, timed_out = await _run_python_subprocess_async(script, timeout=timeout)
    return _parse_answer_output(rc, stdout, stderr, timed_out)

def _format_test_result(tests: List[str], rc: int, stdout: str, stderr: str, timed_out: bool) -> ExecuteResult:
    if not tests:
        return True, "No tests provided.", tuple()
    if timed_out:
        failed = [f"{t} # output: TIMEOUT" for t in tests]
        feedback = "Tests passed:\n\n\nTests failed:\n" + "\n".join(failed)
        return False, feedback, tuple(False for _ in tests)
    for line in reversed(stdout.strip().splitlines()):
        try:
            payload = json.loads(line)
            success_tests = payload.get("success", [])
            failed_tests = payload.get("failed", [])
            state = tuple(bool(x) for x in payload.get("state", []))
            is_passing = len(failed_tests) == 0 and len(success_tests) == len(tests)
            feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:\n" + "\n".join(failed_tests)
            return is_passing, feedback, state
        except Exception:
            continue
    err = stderr.strip() or "Execution failed"
    failed = [f"{t} # output: {err}" for t in tests]
    feedback = "Tests passed:\n\n\nTests failed:\n" + "\n".join(failed)
    return False, feedback, tuple(False for _ in tests)

def _build_humaneval_script(func: str, test: str, entry_point: Optional[str] = None, prompt: Optional[str] = None) -> str:
    clean_func = extract_python_code(func)
    if entry_point and f"def {entry_point}" not in clean_func and prompt:
        candidate = prompt.rstrip() + "\n" + clean_func
        try:
            ast.parse(candidate)
            clean_func = candidate
        except SyntaxError:
            pass
    parts = ["from typing import *", clean_func, test]
    if entry_point and f"check({entry_point})" not in test:
        parts.append(f"check({entry_point})")
    return "\n\n".join(parts) + "\n"

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: float = 10.0, verbose: bool = False) -> ExecuteResult:
        clean = extract_python_code(func)
        if not tests:
            return True, "No tests provided.", tuple()
        script = _TESTS_HARNESS.format(func_repr=repr(clean), tests_repr=repr(tests))
        rc, stdout, stderr, timed_out = _run_python_subprocess_sync(script, timeout=timeout)
        return _format_test_result(tests, rc, stdout, stderr, timed_out)

    async def aexecute(self, func: str, tests: List[str], timeout: float = 10.0, verbose: bool = False) -> ExecuteResult:
        clean = extract_python_code(func)
        if not tests:
            return True, "No tests provided.", tuple()
        script = _TESTS_HARNESS.format(func_repr=repr(clean), tests_repr=repr(tests))
        rc, stdout, stderr, timed_out = await _run_python_subprocess_async(script, timeout=timeout)
        return _format_test_result(tests, rc, stdout, stderr, timed_out)

    def evaluate(
        self,
        name: Optional[str],
        func: str,
        test: str,
        timeout: float = 15.0,
        prompt: Optional[str] = None,
    ) -> bool:
        script = _build_humaneval_script(func=func, test=test, entry_point=name, prompt=prompt)
        rc, _, _, timed_out = _run_python_subprocess_sync(script, timeout=timeout)
        return (not timed_out) and rc == 0

    async def aevaluate(
        self,
        name: Optional[str],
        func: str,
        test: str,
        timeout: float = 15.0,
        prompt: Optional[str] = None,
    ) -> bool:
        script = _build_humaneval_script(func=func, test=test, entry_point=name, prompt=prompt)
        rc, _, _, timed_out = await _run_python_subprocess_async(script, timeout=timeout)
        return (not timed_out) and rc == 0
