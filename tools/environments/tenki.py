"""Tenki cloud execution environment.

Uses the Tenki Sandbox Python SDK to run commands in cloud sandboxes.
Supports persistent sandboxes: when enabled, sandboxes are paused on cleanup
and resumed on next creation, preserving the filesystem across sessions.
"""

import io
import logging
import math
import os
import shlex
import tarfile
import threading
import time
from pathlib import Path

from tools.environments.base import (
    BaseEnvironment,
    _ThreadedProcessHandle,
)
from tools.environments.file_sync import (
    FileSyncManager,
    iter_sync_files,
    quoted_mkdir_command,
    quoted_rm_command,
)

logger = logging.getLogger(__name__)

# Tenki sandboxes run as the unprivileged ``tenki`` user; the guest agent
# scopes the filesystem API to this workdir.
_DEFAULT_WORKDIR = "/home/tenki"
# cwd values the factory passes for a generic container backend that should be
# remapped to the sandbox home rather than used verbatim.
_HOME_ALIASES = {"~", "/root", _DEFAULT_WORKDIR}
# States from which a session can be brought back to RUNNING.
_RESUMABLE_STATES = {"PAUSED", "PAUSING"}
_TERMINAL_STATES = {"TERMINATING", "TERMINATED"}


class TenkiEnvironment(BaseEnvironment):
    """Tenki cloud sandbox execution backend.

    Spawn-per-call via _ThreadedProcessHandle wrapping blocking SDK calls.
    cancel_fn wired to sandbox.pause() for interrupt support (persistent) or
    sandbox.close() (ephemeral). Sessions are tagged with the Hermes task id so
    persistent runs reattach to the same filesystem on the next creation.
    """

    _stdin_mode = "heredoc"
    _snapshot_timeout = 60

    def __init__(
        self,
        image: str = "",
        cwd: str = _DEFAULT_WORKDIR,
        timeout: int = 60,
        cpu: int = 1,
        memory: int = 5120,
        disk: int = 51200,
        persistent_filesystem: bool = True,
        task_id: str = "default",
        project_id: str | None = None,
    ):
        requested_cwd = cwd
        super().__init__(cwd=cwd, timeout=timeout)

        try:
            from tools.lazy_deps import ensure as _lazy_ensure
            _lazy_ensure("terminal.tenki", prompt=False)
        except ImportError:
            pass
        except Exception as e:
            raise ImportError(str(e))
        from tenki_sandbox import Client
        from tenki_sandbox.errors import SandboxError

        self._SandboxError = SandboxError
        self._persistent = persistent_filesystem
        self._task_id = task_id
        self._tag = _task_tag(task_id)
        self._image = image.strip()
        self._lock = threading.Lock()

        self._client = Client()
        self._project_id = _resolve_project_id(self._client, project_id)
        self._sandbox = None

        cpu_cores = max(1, int(cpu))
        memory_mb = max(512, int(memory))
        disk_gb = max(1, math.ceil(disk / 1024))

        if self._persistent:
            self._sandbox = self._reattach()

        if self._sandbox is None:
            create_kwargs = dict(
                project_id=self._project_id,
                cpu_cores=cpu_cores,
                memory_mb=memory_mb,
                disk_size_gb=disk_gb,
                tags=[self._tag],
                metadata={"hermes_task_id": task_id},
            )
            if self._persistent:
                create_kwargs.update(
                    sticky=True,
                    idle_timeout_minutes=120,
                    pause_retention=24 * 3600,
                )
            if self._image:
                create_kwargs["image"] = self._image
            self._sandbox = self._client.create(**create_kwargs)
            logger.info("Tenki: created sandbox %s for task %s",
                        self._sandbox.id, task_id)

        # Detect remote home dir; remap a generic container cwd onto it.
        self._remote_home = _DEFAULT_WORKDIR
        try:
            result = self._sandbox.exec("bash", "-c", "echo $HOME")
            home = result.stdout_text.strip()
            if home:
                self._remote_home = home
                if requested_cwd in _HOME_ALIASES:
                    self.cwd = home
        except Exception:
            if requested_cwd in _HOME_ALIASES:
                self.cwd = self._remote_home
        logger.info("Tenki: resolved home to %s, cwd to %s", self._remote_home, self.cwd)

        self._sync_manager = FileSyncManager(
            get_files_fn=lambda: iter_sync_files(f"{self._remote_home}/.hermes"),
            upload_fn=self._tenki_upload,
            delete_fn=self._tenki_delete,
            bulk_upload_fn=self._tenki_bulk_upload,
            bulk_download_fn=self._tenki_bulk_download,
        )
        self._sync_manager.sync(force=True)
        self.init_session()

    def _reattach(self):
        """Find and resume a prior sandbox for this task id, if any."""
        try:
            candidates = [
                s for s in self._client.list(tags=[self._tag])
                if s.state not in _TERMINAL_STATES
            ]
        except Exception as e:
            logger.warning("Tenki: failed to list sandboxes for task %s: %s",
                           self._task_id, e)
            return None
        if not candidates:
            return None
        sandbox = candidates[0]
        try:
            self._make_ready(sandbox)
            logger.info("Tenki: resumed sandbox %s for task %s",
                        sandbox.id, self._task_id)
            return sandbox
        except Exception as e:
            logger.warning("Tenki: failed to resume sandbox %s: %s", sandbox.id, e)
            return None

    def _make_ready(self, sandbox) -> None:
        """Bring *sandbox* to RUNNING, resuming it if paused."""
        sandbox.refresh()
        if sandbox.state in _RESUMABLE_STATES:
            sandbox.resume()
        if sandbox.state != "RUNNING":
            sandbox.wait_ready(self.timeout if self.timeout > 60 else 120)

    # ------------------------------------------------------------------
    # File sync transport
    # ------------------------------------------------------------------

    def _tenki_upload(self, host_path: str, remote_path: str) -> None:
        """Upload a single file via the sandbox filesystem API."""
        self._sandbox.fs.mkdir(str(Path(remote_path).parent))
        self._sandbox.fs.upload(host_path, remote_path)

    def _tenki_bulk_upload(self, files: list[tuple[str, str]]) -> None:
        """Upload many files in one round trip via a staged tar archive.

        The guest filesystem API is workdir-scoped, so the archive is staged
        inside the workdir and unpacked with ``tar -C /`` to land each file at
        its absolute remote path.
        """
        if not files:
            return
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for host_path, remote_path in files:
                tar.add(host_path, arcname=remote_path.lstrip("/"))
        remote_tar = f"{self._remote_home}/.hermes_upload.{os.getpid()}.tar"
        self._sandbox.fs.write_bytes(remote_tar, buf.getvalue())
        self._sandbox.exec(
            "bash", "-c",
            f"tar xf {shlex.quote(remote_tar)} -C / && rm -f {shlex.quote(remote_tar)}",
        ).check()

    def _tenki_bulk_download(self, dest: Path) -> None:
        """Download remote .hermes/ as a tar archive."""
        rel_base = f"{self._remote_home}/.hermes".lstrip("/")
        remote_tar = f"{self._remote_home}/.hermes_sync.{os.getpid()}.tar"
        self._sandbox.exec(
            "bash", "-c",
            f"tar cf {shlex.quote(remote_tar)} -C / {shlex.quote(rel_base)}",
        ).check()
        self._sandbox.fs.download(remote_tar, str(dest))
        try:
            self._sandbox.exec("bash", "-c", f"rm -f {shlex.quote(remote_tar)}")
        except Exception:
            pass

    def _tenki_delete(self, remote_paths: list[str]) -> None:
        """Batch-delete remote files via exec (rm -f semantics)."""
        self._sandbox.exec("bash", "-c", quoted_rm_command(remote_paths))

    # ------------------------------------------------------------------
    # Sandbox lifecycle
    # ------------------------------------------------------------------

    def _before_execute(self) -> None:
        with self._lock:
            self._make_ready(self._sandbox)
        self._sync_manager.sync()

    def _run_bash(self, cmd_string: str, *, login: bool = False,
                  timeout: int = 120,
                  stdin_data: str | None = None):
        """Return a _ThreadedProcessHandle wrapping a blocking Tenki SDK call."""
        sandbox = self._sandbox
        lock = self._lock
        persistent = self._persistent

        def cancel():
            with lock:
                try:
                    if persistent:
                        sandbox.pause()
                    else:
                        sandbox.close()
                except Exception:
                    pass

        args = ("bash", "-lc", cmd_string) if login else ("bash", "-c", cmd_string)

        def exec_fn() -> tuple[str, int]:
            result = sandbox.exec(*args, timeout=timeout)
            stdout = result.stdout_text
            stderr = result.stderr_text
            if stderr:
                output = f"{stdout}\n{stderr}" if stdout else stderr
            else:
                output = stdout
            return output, result.exit_code

        return _ThreadedProcessHandle(exec_fn, cancel_fn=cancel)

    def cleanup(self):
        with self._lock:
            if self._sandbox is None:
                return

            if self._sync_manager:
                logger.info("Tenki: syncing files from sandbox...")
                try:
                    self._sync_manager.sync_back()
                except Exception as e:
                    logger.warning("Tenki: sync_back failed: %s", e)

            try:
                if self._persistent:
                    self._sandbox.pause()
                    logger.info("Tenki: paused sandbox %s (filesystem preserved)",
                                self._sandbox.id)
                else:
                    self._sandbox.close()
                    logger.info("Tenki: terminated sandbox %s", self._sandbox.id)
            except Exception as e:
                logger.warning("Tenki: cleanup failed: %s", e)
            self._sandbox = None

            try:
                self._client.close()
            except Exception:
                pass


def _task_tag(task_id: str) -> str:
    """Build the lookup tag for a task id (tenki tags are lowercased)."""
    return f"hermes-{task_id}".strip().lower()


def _resolve_project_id(client, project_id: str | None) -> str:
    """Resolve the Tenki project id for sandbox creation.

    Order: explicit argument, ``TENKI_PROJECT_ID`` env var, then auto-discovery
    via ``who_am_i`` when the credential maps to exactly one project.
    """
    explicit = (project_id or os.getenv("TENKI_PROJECT_ID") or "").strip()
    if explicit:
        return explicit

    try:
        identity = client.who_am_i()
    except Exception as e:
        raise ValueError(
            "Tenki: could not resolve a project id. Set TENKI_PROJECT_ID "
            f"(failed to query identity: {e})."
        ) from e

    projects = [
        (ws.id, p.id, p.name)
        for ws in identity.workspaces
        for p in ws.projects
    ]
    if len(projects) == 1:
        return projects[0][1]
    if not projects:
        raise ValueError(
            "Tenki: no projects available for this credential. Create a "
            "project and set TENKI_PROJECT_ID."
        )
    listing = ", ".join(f"{name}={pid}" for _, pid, name in projects)
    raise ValueError(
        "Tenki: multiple projects available; set TENKI_PROJECT_ID to one of: "
        f"{listing}."
    )
