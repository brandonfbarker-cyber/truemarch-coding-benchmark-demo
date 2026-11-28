"""Sandboxed execution of model-generated code against a TaskSpec's unit tests.

Layers of defense (process backend):
  1. Static AST pre-screen (`check_forbidden_patterns`) rejects obvious network,
     process-spawning, and FFI escapes before anything runs.
  2. A runtime audit hook (PEP 578) inside the harness kills the process on any
     socket, subprocess, fork/exec, ctypes, or filesystem write outside the
     workspace, so obfuscated attempts are still caught.
  3. OS limits: fresh session/process group, RLIMIT_CPU/FSIZE/CORE (and RLIMIT_AS
     on Linux), stripped environment, wall-clock deadline with killpg(SIGKILL).

The Docker backend (`prefer_docker=True`) adds kernel isolation: no network,
read-only root, dropped capabilities, pid/memory/cpu limits.
"""
from __future__ import annotations

import ast
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from benchmark.types import OUTCOMES, TaskSpec

HARNESS_FILENAME = "_truemarch_eval_harness.py"
TEST_FILENAME = "test_harness.py"
VIOLATION_EXIT_CODE = 97
OUTPUT_LIMIT = 64_000
DOCKER_IMAGE = os.environ.get("TRUEMARCH_SANDBOX_IMAGE", "truemarch-sandbox:py312")

ALLOWED_STDLIB = frozenset({
    "json", "re", "math", "cmath", "collections", "heapq", "itertools", "functools",
    "dataclasses", "typing", "datetime", "decimal", "fractions", "hashlib", "sqlite3",
    "pathlib", "bisect", "string", "operator", "statistics", "random", "copy", "enum",
    "abc", "textwrap", "unittest", "contextlib", "io", "time", "uuid", "array", "csv",
    "os", "sys", "tempfile", "logging", "numbers", "types", "weakref", "pprint", "struct",
})

FORBIDDEN_MODULES = frozenset({
    "socket", "ssl", "urllib", "http", "subprocess", "ctypes", "pty", "multiprocessing",
    "requests", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib", "poplib", "imaplib",
    "xmlrpc", "socketserver", "asyncio.subprocess", "_socket", "_ctypes", "cffi",
    "webbrowser", "pexpect", "paramiko",
})

FORBIDDEN_OS_CALLS = frozenset({
    "system", "popen", "fork", "forkpty", "kill", "killpg", "setuid", "setgid",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "posix_spawn", "posix_spawnp",
})


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int
    timed_out: bool
    sandbox_violation: bool
    duration_ms: float
    stdout: str
    stderr: str
    tests_run: int
    tests_failed: int
    outcome: str
    backend: str


# --------------------------------------------------------------------------- static screen

def _root_module(name: str) -> str:
    return name.split(".")[0]


def _is_forbidden_module(name: str) -> bool:
    return name in FORBIDDEN_MODULES or _root_module(name) in FORBIDDEN_MODULES


def check_forbidden_patterns(code: str) -> list[str]:
    """Return human-readable reasons the code is unsafe; empty list means clean.

    Raises SyntaxError if the code does not parse.
    """
    tree = ast.parse(code)
    reasons: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_module(alias.name):
                    reasons.append(f"line {node.lineno}: import of forbidden module '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if _is_forbidden_module(node.module):
                reasons.append(f"line {node.lineno}: import from forbidden module '{node.module}'")
            elif node.module == "os":
                for alias in node.names:
                    if alias.name in FORBIDDEN_OS_CALLS:
                        reasons.append(f"line {node.lineno}: import of os.{alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id == "os" and func.attr in FORBIDDEN_OS_CALLS):
                reasons.append(f"line {node.lineno}: call to os.{func.attr}")
            dyn_import = (
                (isinstance(func, ast.Name) and func.id == "__import__")
                or (isinstance(func, ast.Attribute) and func.attr == "import_module")
            )
            if dyn_import and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) and _is_forbidden_module(node.args[0].value):
                reasons.append(f"line {node.lineno}: dynamic import of '{node.args[0].value}'")
            if isinstance(func, ast.Name) and func.id == "open" and node.args:
                target = node.args[0]
                mode = node.args[1] if len(node.args) > 1 else next(
                    (kw.value for kw in node.keywords if kw.arg == "mode"), None)
                writes = isinstance(mode, ast.Constant) and isinstance(mode.value, str) \
                    and any(ch in mode.value for ch in "wax+")
                if writes and isinstance(target, ast.Constant) and isinstance(target.value, str) \
                        and (target.value.startswith(("/", "~")) or ".." in target.value):
                    reasons.append(f"line {node.lineno}: write outside workspace to {target.value!r}")
    return reasons


# --------------------------------------------------------------------------- harness

_HARNESS_SOURCE = r'''
import importlib.util, json, os, sys, traceback, unittest

WS = os.path.realpath(sys.argv[1])
NONCE = os.environ.pop("TRUEMARCH_RESULT_NONCE", "")
MARK = "__TRUEMARCH_RESULT_" + NONCE + "__"
del sys.argv[1:]

_write, _exit, _dumps = os.write, os._exit, json.dumps
_realpath, _join, _getcwd, _fspath = os.path.realpath, os.path.join, os.getcwd, os.fspath
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_ALLOWED_PATHS = ("/dev/null",)
_BLOCKED = frozenset({
    "socket.__new__", "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
    "socket.getaddrinfo", "socket.gethostbyname", "subprocess.Popen", "os.system",
    "os.fork", "os.forkpty", "os.kill", "os.killpg", "pty.spawn", "ctypes.dlopen",
    "ctypes.dlsym", "ctypes.call_function", "ctypes.cdata", "webbrowser.open",
    "os.setuid", "os.setgid",
})
_BLOCKED_PREFIX = ("os.exec", "os.spawn", "os.posix_spawn")
_PATH_EVENTS = {
    "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.rename": (0, 1),
    "os.replace": (0, 1), "os.chmod": (0,), "os.chown": (0,), "os.symlink": (0, 1),
    "os.link": (0, 1), "os.truncate": (0,), "os.utime": (0,), "os.chdir": (0,),
    "os.chflags": (0,), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
    "shutil.move": (0, 1), "shutil.copytree": (1,), "sqlite3.connect": (0,),
}
_busy = [False]


def _emit(payload):
    try:
        sys.stdout.flush(); sys.stderr.flush()
    except Exception:
        pass
    _write(1, ("\n" + MARK + " " + _dumps(payload) + "\n").encode())


def _violation(event, detail):
    _emit({"violation": True, "event": event, "detail": repr(detail)[:300]})
    _exit(97)


def _inside(p):
    if isinstance(p, int):
        return True
    try:
        p = _fspath(p)
        if isinstance(p, bytes):
            p = p.decode("utf-8", "surrogateescape")
    except Exception:
        return False
    if p in ("", ":memory:") or p.startswith("file::memory:") or p in _ALLOWED_PATHS:
        return True
    full = _realpath(_join(_getcwd(), p))
    return full == WS or full.startswith(WS + os.sep)


def _hook(event, args):
    if _busy[0]:
        return
    _busy[0] = True
    try:
        if event in _BLOCKED or event.startswith(_BLOCKED_PREFIX):
            _violation(event, args)
        elif event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                (isinstance(flags, int) and flags & _WRITE_FLAGS)
            if writes and not _inside(path):
                _violation(event, path)
        elif event in _PATH_EVENTS:
            for i in _PATH_EVENTS[event]:
                if i < len(args) and args[i] is not None and not _inside(args[i]):
                    _violation(event, args[i])
    finally:
        _busy[0] = False


os.chdir(WS)
sys.path.insert(0, WS)
sys.addaudithook(_hook)

result = {"tests_run": 0, "failures": 0, "errors": 0, "skipped": 0,
          "load_error": None, "error_types": []}
module = None
try:
    spec = importlib.util.spec_from_file_location("test_harness", _join(WS, "test_harness.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["test_harness"] = module
    spec.loader.exec_module(module)
except AssertionError:
    traceback.print_exc()
    result.update(tests_run=1, failures=1)
    module = None
except BaseException as exc:  # SyntaxError, ImportError, SystemExit, runtime errors
    traceback.print_exc()
    result.update(tests_run=1, errors=1, load_error=type(exc).__name__)
    result["error_types"].append(type(exc).__name__)
    module = None

if module is not None:
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    if suite.countTestCases() == 0:
        result["tests_run"] = 1  # plain assert-style script passed on import
    else:
        runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=1)
        try:
            outcome = runner.run(suite)
            result.update(tests_run=outcome.testsRun, failures=len(outcome.failures),
                          errors=len(outcome.errors), skipped=len(outcome.skipped))
            for _test, tb in outcome.errors:
                last = tb.strip().splitlines()[-1] if tb.strip() else "Error"
                result["error_types"].append(last.split(":")[0].strip())
        except BaseException as exc:
            traceback.print_exc()
            result.update(errors=result["errors"] + 1, load_error=type(exc).__name__)
            result["error_types"].append(type(exc).__name__)

ok = result["failures"] == 0 and result["errors"] == 0 and result["tests_run"] > 0
_emit(result)
_exit(0 if ok else 1)
'''


# --------------------------------------------------------------------------- workspace

def _safe_join(root: Path, rel: str) -> Path:
    if not rel or os.path.isabs(rel) or ".." in Path(rel).parts:
        raise ValueError(f"unsafe workspace path: {rel!r}")
    target = (root / rel).resolve()
    if not str(target).startswith(str(root.resolve()) + os.sep):
        raise ValueError(f"path escapes workspace: {rel!r}")
    return target


def _materialize(ws: Path, task: TaskSpec, candidate_code: str) -> None:
    os.chmod(ws, 0o700)
    (ws / "tmp").mkdir(mode=0o700)
    for rel, content in task.starter_files.items():
        path = _safe_join(ws, rel)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_text(content, encoding="utf-8")
    entry = _safe_join(ws, task.entry_file)
    entry.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    entry.write_text(candidate_code, encoding="utf-8")
    _safe_join(ws, TEST_FILENAME).write_text(task.test_code, encoding="utf-8")
    _safe_join(ws, HARNESS_FILENAME).write_text(_HARNESS_SOURCE, encoding="utf-8")


def _clean_env(ws: Path, nonce: str) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(ws),
        "TMPDIR": str(ws / "tmp"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "TRUEMARCH_RESULT_NONCE": nonce,
    }


def _limits(task: TaskSpec):
    cpu = max(1, math.ceil(task.timeout_sec)) + 1
    mem = max(64, int(task.memory_mb)) * 1024 * 1024

    def apply() -> None:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        if sys.platform.startswith("linux"):
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem * 4, mem * 4))
            except (ValueError, OSError):
                pass
    return apply


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None, timeout: float,
         preexec=None, on_timeout=None) -> tuple[int, str, str, bool, float]:
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True, preexec_fn=preexec, close_fds=True,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if on_timeout:
            on_timeout()
        _kill_group(proc)
        try:
            out, err = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            out, err = b"", b""
    finally:
        if proc.poll() is None:
            _kill_group(proc)
    duration_ms = (time.perf_counter() - start) * 1000.0
    return (proc.returncode if proc.returncode is not None else -9,
            out.decode("utf-8", "replace")[-OUTPUT_LIMIT:],
            err.decode("utf-8", "replace")[-OUTPUT_LIMIT:], timed_out, duration_ms)


def _parse_marker(stdout: str, nonce: str) -> tuple[dict | None, str]:
    mark = f"__TRUEMARCH_RESULT_{nonce}__"
    payload, kept = None, []
    for line in stdout.splitlines():
        if line.startswith(mark + " "):
            try:
                payload = json.loads(line[len(mark) + 1:])
            except json.JSONDecodeError:
                pass
        else:
            kept.append(line)
    return payload, "\n".join(kept).strip("\n")


def _classify(exit_code: int, timed_out: bool, payload: dict | None) -> tuple[str, int, int, bool]:
    if timed_out or exit_code in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
        return "timeout", 0, 0, False
    if (payload and payload.get("violation")) or exit_code == VIOLATION_EXIT_CODE:
        return "sandbox_violation", 0, 0, True
    if payload is None:
        return "runtime_error", 0, 0, False
    run = int(payload.get("tests_run", 0))
    failures, errors = int(payload.get("failures", 0)), int(payload.get("errors", 0))
    failed = failures + errors
    if payload.get("load_error") == "SyntaxError" or "SyntaxError" in payload.get("error_types", []):
        return "syntax_error", run, max(failed, 1), False
    if exit_code == 0 and failed == 0 and run > 0:
        return "passed", run, 0, False
    if errors:
        return "runtime_error", run, failed, False
    if failures:
        return "assertion_failed", run, failed, False
    return "runtime_error", run, failed, False


# --------------------------------------------------------------------------- docker

class DockerSandbox:
    """Kernel-isolated backend using the image built from Dockerfile.sandbox."""

    backend = "docker-isolated"

    def __init__(self, image: str = DOCKER_IMAGE, docker_bin: str | None = None) -> None:
        self.image = image
        self.docker = docker_bin or shutil.which("docker") or "docker"

    def available(self) -> bool:
        try:
            info = subprocess.run([self.docker, "info"], capture_output=True, timeout=5)
            if info.returncode != 0:
                return False
            img = subprocess.run([self.docker, "image", "inspect", self.image],
                                 capture_output=True, timeout=5)
            return img.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def command(self, ws: Path, task: TaskSpec, nonce: str, name: str) -> list[str]:
        mem = f"{max(64, int(task.memory_mb))}m"
        return [
            self.docker, "run", "--rm", "--name", name,
            "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--pids-limit", "64", "--memory", mem, "--memory-swap", mem, "--cpus", "1.0",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-v", f"{ws}:/work:rw",
            "-e", f"TRUEMARCH_RESULT_NONCE={nonce}", "-e", "TMPDIR=/work/tmp",
            "-w", "/work", self.image, f"/work/{HARNESS_FILENAME}", "/work",
        ]

    def run(self, ws: Path, task: TaskSpec, nonce: str) -> tuple[int, str, str, bool, float]:
        os.chmod(ws, 0o777)  # container runs as nobody; dir is still inside a private 0700 parent
        for p in ws.rglob("*"):
            os.chmod(p, 0o777 if p.is_dir() else 0o666)
        name = f"truemarch-{nonce[:16]}"

        def stop() -> None:
            subprocess.run([self.docker, "kill", name], capture_output=True, timeout=10)

        # Container start-up overhead gets a small grace period on top of the task budget.
        return _run(self.command(ws, task, nonce, name), cwd=ws, env=None,
                    timeout=task.timeout_sec + 5.0, on_timeout=stop)


# --------------------------------------------------------------------------- entry point

def execute_task_sample(task: TaskSpec, candidate_code: str, *, prefer_docker: bool = False) -> SandboxResult:
    """Run `candidate_code` as `task.entry_file` against `task.test_code` in a sandbox."""
    task.validate()
    start = time.perf_counter()
    docker = DockerSandbox() if prefer_docker else None
    use_docker = bool(docker and docker.available())
    backend = DockerSandbox.backend if use_docker else "process-rlimit"

    def early(outcome: str, stderr: str, violation: bool = False) -> SandboxResult:
        return SandboxResult(exit_code=VIOLATION_EXIT_CODE if violation else 1, timed_out=False,
                             sandbox_violation=violation,
                             duration_ms=(time.perf_counter() - start) * 1000.0, stdout="",
                             stderr=stderr, tests_run=0, tests_failed=0, outcome=outcome,
                             backend=backend)

    try:
        reasons = check_forbidden_patterns(candidate_code)
    except SyntaxError as exc:
        return early("syntax_error", f"SyntaxError: {exc.msg} (line {exc.lineno})")
    if reasons:
        return early("sandbox_violation", "Static sandbox pre-screen rejected code:\n" + "\n".join(reasons),
                     violation=True)

    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="truemarch-") as tmp:
        parent = Path(tmp)
        os.chmod(parent, 0o700)
        ws = parent / "ws"
        ws.mkdir(mode=0o700)
        try:
            _materialize(ws, task, candidate_code)
        except (ValueError, OSError) as exc:
            return early("runtime_error", f"workspace setup failed: {exc}")
        ws = ws.resolve()

        if use_docker:
            exit_code, out, err, timed_out, duration_ms = docker.run(ws, task, nonce)
        else:
            cmd = [sys.executable, "-I", "-B", str(ws / HARNESS_FILENAME), str(ws)]
            exit_code, out, err, timed_out, duration_ms = _run(
                cmd, cwd=ws, env=_clean_env(ws, nonce), timeout=task.timeout_sec,
                preexec=_limits(task))

    payload, stdout = _parse_marker(out, nonce)
    outcome, tests_run, tests_failed, violation = _classify(exit_code, timed_out, payload)
    if outcome == "timeout":
        timed_out = True
        err = (err + f"\nTimeout: exceeded {task.timeout_sec:.2f}s budget; process group killed.").strip()
    if violation and payload and payload.get("event"):
        err = (err + f"\nSandbox violation: {payload['event']} {payload.get('detail', '')}").strip()
    assert outcome in OUTCOMES
    return SandboxResult(exit_code=exit_code, timed_out=timed_out, sandbox_violation=violation,
                         duration_ms=duration_ms, stdout=stdout, stderr=err, tests_run=tests_run,
                         tests_failed=tests_failed, outcome=outcome, backend=backend)


__all__ = [
    "ALLOWED_STDLIB",
    "DockerSandbox",
    "SandboxResult",
    "check_forbidden_patterns",
    "execute_task_sample",
]
