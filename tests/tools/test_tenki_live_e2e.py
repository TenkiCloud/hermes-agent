"""Live end-to-end test for the Tenki backend.

Skipped unless the ``tenki-sandbox`` SDK is installed and ``TENKI_API_KEY`` is
set. Runs against the real Tenki API, so it is opt-in:

    TENKI_API_KEY=tk_... TENKI_PROJECT_ID=proj_... \
        pytest tests/tools/test_tenki_live_e2e.py -v
"""

import os
import uuid

import pytest

pytest.importorskip("tenki_sandbox")

if not os.getenv("TENKI_API_KEY"):
    pytest.skip("TENKI_API_KEY not set", allow_module_level=True)


@pytest.fixture()
def env():
    from tools.environments.tenki import TenkiEnvironment

    e = TenkiEnvironment(
        timeout=120,
        cpu=1,
        memory=2048,
        persistent_filesystem=False,
        task_id=f"e2e-{uuid.uuid4().hex[:8]}",
    )
    try:
        yield e
    finally:
        e.cleanup()


def test_exec_roundtrip(env):
    result = env.execute("echo hello-from-tenki")
    assert result["returncode"] == 0
    assert "hello-from-tenki" in result["output"]


def test_exit_code_propagates(env):
    result = env.execute("exit 7")
    assert result["returncode"] == 7


def test_cwd_tracked_across_commands(env):
    env.execute("mkdir -p sub && cd sub")
    result = env.execute("pwd")
    assert result["returncode"] == 0
    assert result["output"].strip().endswith("/sub")


def test_file_persists_within_session(env):
    env.execute("echo persisted > /home/tenki/note.txt")
    result = env.execute("cat /home/tenki/note.txt")
    assert "persisted" in result["output"]


def test_stderr_surfaces(env):
    result = env.execute("echo oops >&2")
    assert "oops" in result["output"]
