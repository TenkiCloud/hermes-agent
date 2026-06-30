"""Unit tests for the Tenki cloud sandbox environment backend."""

import threading
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Helpers to build mock Tenki SDK objects
# ---------------------------------------------------------------------------

def _make_result(stdout="", stderr="", exit_code=0):
    res = SimpleNamespace(
        stdout_text=stdout,
        stderr_text=stderr,
        exit_code=exit_code,
    )
    res.check = lambda: res
    return res


def _make_sandbox(sandbox_id="sb-123", state="RUNNING"):
    sb = MagicMock()
    sb.id = sandbox_id
    sb.state = state
    sb.exec.return_value = _make_result()
    sb.fs = MagicMock()
    return sb


def _identity(projects):
    """Build a who_am_i identity from a list of (workspace_id, project_id, name)."""
    ws_map = {}
    for ws_id, pid, name in projects:
        ws_map.setdefault(ws_id, []).append(SimpleNamespace(id=pid, name=name))
    workspaces = tuple(
        SimpleNamespace(id=ws_id, name=ws_id, projects=tuple(ps))
        for ws_id, ps in ws_map.items()
    )
    return SimpleNamespace(owner_type="WORKSPACE", owner_id="o", workspaces=workspaces)


def _patch_tenki_imports(monkeypatch):
    """Patch the tenki SDK so TenkiEnvironment imports without it installed."""
    import sys

    tenki_mod = types.ModuleType("tenki_sandbox")
    tenki_mod.Client = MagicMock
    errors_mod = types.ModuleType("tenki_sandbox.errors")
    errors_mod.SandboxError = type("SandboxError", (Exception,), {})
    tenki_mod.errors = errors_mod

    monkeypatch.setitem(sys.modules, "tenki_sandbox", tenki_mod)
    monkeypatch.setitem(sys.modules, "tenki_sandbox.errors", errors_mod)
    return tenki_mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tenki_sdk(monkeypatch):
    return _patch_tenki_imports(monkeypatch)


@pytest.fixture()
def make_env(tenki_sdk, monkeypatch):
    """Factory that creates a TenkiEnvironment with a mocked SDK."""
    monkeypatch.setattr("tools.environments.base.is_interrupted", lambda: False)
    monkeypatch.setattr("tools.lazy_deps.ensure", lambda *a, **k: None, raising=False)
    # Prevent skills/credential sync from consuming mock exec/fs calls
    monkeypatch.setattr("tools.credential_files.get_credential_file_mounts", lambda: [])
    monkeypatch.setattr("tools.credential_files.iter_skills_files", lambda **kw: [])
    monkeypatch.setattr("tools.credential_files.iter_cache_files", lambda **kw: [])
    # Default: resolve project id from the environment so who_am_i is not needed.
    monkeypatch.setenv("TENKI_PROJECT_ID", "proj_test")

    def _factory(
        sandbox=None,
        list_return=None,
        identity=None,
        home_dir="/home/tenki",
        persistent=True,
        project_in_env=True,
        **kwargs,
    ):
        if not project_in_env:
            monkeypatch.delenv("TENKI_PROJECT_ID", raising=False)

        sandbox = sandbox or _make_sandbox()
        sandbox.exec.return_value = _make_result(stdout=home_dir)

        mock_client = MagicMock()
        mock_client.create.return_value = sandbox
        mock_client.list.return_value = list(list_return) if list_return is not None else []
        if identity is not None:
            mock_client.who_am_i.return_value = identity

        tenki_sdk.Client = MagicMock(return_value=mock_client)

        from tools.environments.tenki import TenkiEnvironment

        env = TenkiEnvironment(persistent_filesystem=persistent, **kwargs)
        env._mock_client = mock_client
        return env

    return _factory


# ---------------------------------------------------------------------------
# Constructor / cwd resolution
# ---------------------------------------------------------------------------

class TestCwdResolution:
    def test_default_cwd_resolves_home(self, make_env):
        env = make_env(home_dir="/home/testuser")
        assert env.cwd == "/home/testuser"

    def test_tilde_cwd_resolves_home(self, make_env):
        env = make_env(cwd="~", home_dir="/home/testuser")
        assert env.cwd == "/home/testuser"

    def test_root_alias_resolves_home(self, make_env):
        env = make_env(cwd="/root", home_dir="/home/tenki")
        assert env.cwd == "/home/tenki"

    def test_explicit_cwd_not_overridden(self, make_env):
        env = make_env(cwd="/workspace", home_dir="/home/tenki")
        assert env.cwd == "/workspace"

    def test_home_detection_failure_keeps_default_cwd(self, make_env):
        sb = _make_sandbox()
        sb.exec.side_effect = RuntimeError("exec failed")
        env = make_env(sandbox=sb)
        assert env.cwd == "/home/tenki"


# ---------------------------------------------------------------------------
# Project id resolution
# ---------------------------------------------------------------------------

class TestProjectResolution:
    def test_env_var_used_for_create(self, make_env):
        env = make_env()
        assert env._mock_client.create.call_args.kwargs["project_id"] == "proj_test"

    def test_who_am_i_single_project(self, make_env):
        env = make_env(
            project_in_env=False,
            identity=_identity([("ws1", "proj_only", "Solo")]),
        )
        assert env._mock_client.create.call_args.kwargs["project_id"] == "proj_only"

    def test_who_am_i_multiple_projects_raises(self, make_env):
        with pytest.raises(ValueError, match="multiple projects"):
            make_env(
                project_in_env=False,
                identity=_identity([("ws1", "p1", "A"), ("ws1", "p2", "B")]),
            )

    def test_who_am_i_no_projects_raises(self, make_env):
        with pytest.raises(ValueError, match="no projects"):
            make_env(project_in_env=False, identity=_identity([]))


# ---------------------------------------------------------------------------
# Sandbox persistence / resume
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_persistent_resumes_paused_sandbox(self, make_env):
        existing = _make_sandbox(sandbox_id="sb-existing", state="PAUSED")
        existing.exec.return_value = _make_result(stdout="/home/tenki")
        env = make_env(list_return=[existing], persistent=True, task_id="mytask")
        existing.resume.assert_called_once()
        env._mock_client.list.assert_called_once_with(tags=["hermes-mytask"])
        env._mock_client.create.assert_not_called()

    def test_persistent_reuses_running_sandbox_without_resume(self, make_env):
        existing = _make_sandbox(sandbox_id="sb-running", state="RUNNING")
        existing.exec.return_value = _make_result(stdout="/home/tenki")
        env = make_env(list_return=[existing], persistent=True, task_id="mytask")
        existing.resume.assert_not_called()
        env._mock_client.create.assert_not_called()

    def test_persistent_skips_terminated_and_creates(self, make_env):
        dead = _make_sandbox(sandbox_id="sb-dead", state="TERMINATED")
        env = make_env(list_return=[dead], persistent=True, task_id="mytask")
        env._mock_client.create.assert_called_once()

    def test_persistent_creates_when_none_found(self, make_env):
        env = make_env(persistent=True, task_id="mytask")
        env._mock_client.create.assert_called_once()
        kwargs = env._mock_client.create.call_args.kwargs
        assert kwargs["tags"] == ["hermes-mytask"]
        assert kwargs["sticky"] is True

    def test_non_persistent_skips_lookup(self, make_env):
        env = make_env(persistent=False)
        env._mock_client.list.assert_not_called()
        env._mock_client.create.assert_called_once()
        assert "sticky" not in env._mock_client.create.call_args.kwargs


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

class TestCleanup:
    def test_persistent_cleanup_pauses_sandbox(self, make_env):
        env = make_env(persistent=True)
        sb = env._sandbox
        env.cleanup()
        sb.pause.assert_called_once()

    def test_non_persistent_cleanup_closes_sandbox(self, make_env):
        env = make_env(persistent=False)
        sb = env._sandbox
        env.cleanup()
        sb.close.assert_called_once()

    def test_cleanup_idempotent(self, make_env):
        env = make_env(persistent=True)
        env.cleanup()
        env.cleanup()

    def test_cleanup_swallows_errors(self, make_env):
        env = make_env(persistent=True)
        env._sandbox.pause.side_effect = RuntimeError("pause failed")
        env.cleanup()
        assert env._sandbox is None


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------

class TestExecute:
    def _seq(self, sb, *results):
        sb.exec.side_effect = [
            _make_result(stdout="/home/tenki"),   # $HOME
            _make_result(exit_code=0),             # init_session
            *results,
        ]
        sb.state = "RUNNING"

    def test_basic_command(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="hello", exit_code=0))
        env = make_env(sandbox=sb)
        result = env.execute("echo hello")
        assert "hello" in result["output"]
        assert result["returncode"] == 0

    def test_stderr_combined_into_output(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="out", stderr="err", exit_code=0))
        env = make_env(sandbox=sb)
        result = env.execute("echo")
        assert "out" in result["output"]
        assert "err" in result["output"]

    def test_sdk_timeout_passed_to_exec(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="ok", exit_code=0))
        env = make_env(sandbox=sb, timeout=42)
        env.execute("echo hello")
        assert sb.exec.call_args_list[-1].kwargs["timeout"] == 42

    def test_timeout_returns_exit_code_124(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="", exit_code=124))
        env = make_env(sandbox=sb)
        result = env.execute("sleep 300", timeout=5)
        assert result["returncode"] == 124

    def test_nonzero_exit_code(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="not found", exit_code=127))
        env = make_env(sandbox=sb)
        result = env.execute("bad_cmd")
        assert result["returncode"] == 127

    def test_stdin_data_wraps_heredoc(self, make_env):
        sb = _make_sandbox()
        self._seq(sb, _make_result(stdout="ok", exit_code=0))
        env = make_env(sandbox=sb)
        env.execute("python3", stdin_data="print('hi')")
        cmd = sb.exec.call_args_list[-1].args[-1]
        assert "HERMES_STDIN_" in cmd
        assert "hi" in cmd

    def test_sdk_error_surfaces_as_rc_1(self, make_env, tenki_sdk):
        sb = _make_sandbox()
        sb.exec.side_effect = [
            _make_result(stdout="/home/tenki"),
            _make_result(exit_code=0),
            tenki_sdk.errors.SandboxError("boom"),
        ]
        sb.state = "RUNNING"
        env = make_env(sandbox=sb)
        result = env.execute("echo x")
        assert result["returncode"] == 1


# ---------------------------------------------------------------------------
# Resource conversion
# ---------------------------------------------------------------------------

class TestResourceConversion:
    def _create_kwargs(self, env):
        return env._mock_client.create.call_args.kwargs

    def test_memory_passed_as_mb(self, make_env):
        env = make_env(memory=4096)
        assert self._create_kwargs(env)["memory_mb"] == 4096

    def test_disk_converted_to_gb(self, make_env):
        env = make_env(disk=51200)
        assert self._create_kwargs(env)["disk_size_gb"] == 50

    def test_small_disk_clamped_to_1gb(self, make_env):
        env = make_env(disk=100)
        assert self._create_kwargs(env)["disk_size_gb"] == 1

    def test_cpu_cores_floor_of_1(self, make_env):
        env = make_env(cpu=0)
        assert self._create_kwargs(env)["cpu_cores"] == 1


# ---------------------------------------------------------------------------
# Image forwarding
# ---------------------------------------------------------------------------

class TestImage:
    def test_empty_image_not_forwarded(self, make_env):
        env = make_env(image="")
        assert "image" not in env._mock_client.create.call_args.kwargs

    def test_explicit_image_forwarded(self, make_env):
        env = make_env(image="myws/base:1")
        assert env._mock_client.create.call_args.kwargs["image"] == "myws/base:1"


# ---------------------------------------------------------------------------
# Interrupt
# ---------------------------------------------------------------------------

class TestInterrupt:
    def test_interrupt_pauses_sandbox_and_returns_130(self, make_env, monkeypatch):
        sb = _make_sandbox()
        sb.state = "RUNNING"
        event = threading.Event()
        calls = {"n": 0}

        def exec_side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return _make_result(stdout="/home/tenki")
            if calls["n"] == 2:
                return _make_result(exit_code=0)
            event.wait(timeout=5)
            return _make_result(stdout="done", exit_code=0)

        sb.exec.side_effect = exec_side_effect
        env = make_env(sandbox=sb)

        monkeypatch.setattr("tools.environments.base.is_interrupted", lambda: True)
        try:
            result = env.execute("sleep 10")
            assert result["returncode"] == 130
            sb.pause.assert_called()
        finally:
            event.set()


# ---------------------------------------------------------------------------
# Ready / resume on execute
# ---------------------------------------------------------------------------

class TestEnsureReady:
    def test_resumes_paused_before_execute(self, make_env):
        env = make_env()
        env._sandbox.exec.side_effect = None
        env._sandbox.exec.return_value = _make_result(stdout="x", exit_code=0)
        env._sandbox.state = "PAUSED"
        env.execute("echo x")
        env._sandbox.resume.assert_called()

    def test_running_sandbox_not_resumed(self, make_env):
        env = make_env()
        env._sandbox.resume.reset_mock()
        env._sandbox.exec.return_value = _make_result(stdout="x", exit_code=0)
        env._sandbox.state = "RUNNING"
        env.execute("echo x")
        env._sandbox.resume.assert_not_called()


# ---------------------------------------------------------------------------
# Terminal requirements gate (so the terminal/file tools load for tenki)
# ---------------------------------------------------------------------------

class TestRequirements:
    def test_requirements_true_with_key(self, tenki_sdk, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "tenki")
        monkeypatch.setenv("TENKI_API_KEY", "tk_test")
        from tools.terminal_tool import check_terminal_requirements
        assert check_terminal_requirements() is True

    def test_requirements_true_with_auth_token(self, tenki_sdk, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "tenki")
        monkeypatch.delenv("TENKI_API_KEY", raising=False)
        monkeypatch.setenv("TENKI_AUTH_TOKEN", "tok")
        from tools.terminal_tool import check_terminal_requirements
        assert check_terminal_requirements() is True

    def test_requirements_false_without_credentials(self, tenki_sdk, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "tenki")
        monkeypatch.delenv("TENKI_API_KEY", raising=False)
        monkeypatch.delenv("TENKI_AUTH_TOKEN", raising=False)
        from tools.terminal_tool import check_terminal_requirements
        assert check_terminal_requirements() is False


# ---------------------------------------------------------------------------
# Sync safety: shell-metacharacter quoting on delete
# ---------------------------------------------------------------------------

class TestSyncSafety:
    def test_delete_quotes_paths(self, make_env):
        env = make_env()
        env._sandbox.exec.reset_mock()
        env._sandbox.exec.return_value = _make_result(exit_code=0)
        env._tenki_delete(["/home/tenki/.hermes/evil; touch /tmp/pwned"])
        cmd = env._sandbox.exec.call_args.args[-1]
        assert cmd == "rm -f '/home/tenki/.hermes/evil; touch /tmp/pwned'"

    def test_single_upload_makes_parent_dir(self, make_env, tmp_path):
        env = make_env()
        host_file = tmp_path / "token.txt"
        host_file.write_text("secret", encoding="utf-8")
        env._tenki_upload(str(host_file), "/home/tenki/.hermes/skills/a.md")
        env._sandbox.fs.mkdir.assert_called_with("/home/tenki/.hermes/skills")
        env._sandbox.fs.upload.assert_called_with(
            str(host_file), "/home/tenki/.hermes/skills/a.md"
        )
