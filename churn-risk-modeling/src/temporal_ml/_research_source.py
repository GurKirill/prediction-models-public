"""Process-local source authority. Only the owning isolated worker issues this binding."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata as metadata
import json
from pathlib import Path
import shlex
import sys
from typing import Any, cast
from urllib.parse import unquote, urlsplit

from .policy import Project


class ResearchAuthorityError(ValueError):
    """Terminal integrity failure. A fresh parse preserves the frozen evidence bytes."""

    def __init__(self, message: str, *, evidence=None, restart_command: str = ""):
        super().__init__(message)
        self._partial = json.dumps(evidence or {}, allow_nan=False, sort_keys=True)
        self._secondary_storage: list[str] = []
        self.restart_command = restart_command

    @property
    def evidence(self) -> dict:
        facts = json.loads(self._partial)
        if self._secondary_storage:
            facts.setdefault("secondary_storage_failures", []).extend(
                json.loads(record) for record in self._secondary_storage
            )
        return facts

    def _retain_storage_failure(self, error: ResearchAuthorityError) -> None:
        self._secondary_storage.append(json.dumps(error.evidence, allow_nan=False, sort_keys=True))

    def context(self, **details) -> ResearchAuthorityError:
        return ResearchAuthorityError(
            str(self), evidence={**self.evidence, **details}, restart_command=self.restart_command
        )


def _restart(root: Path | None, project: Project, install: str | None = None) -> str:
    if root is not None and not root.is_absolute():
        root = None
    if install is None:
        install = "wheel"
        # Publication metadata supplies a diagnostic hint only. No authority is issued here.
        name = {"churn": "churn-risk-modeling", "activation": "onboarding-health-score"}.get(
            project
        )
        if name:
            for dist in metadata.distributions(name=name):
                direct = json.loads(dist.read_text("direct_url.json") or "{}")
                if direct.get("dir_info", {}).get("editable"):
                    install = "editable"
                    root = root or Path(unquote(urlsplit(direct["url"]).path))
                break
    root = root or Path("/abs/PROJECT")
    return shlex.join(
        [
            sys.executable,
            "-I",
            "-B",
            str(root / "scripts/research_worker.py"),
            "--project-root",
            str(root),
            "--install",
            install,
            "--action",
            "research",
        ]
    )


def _state(project: Project, root: Path | None = None):
    main = sys.modules["__main__"]
    reader = getattr(main, "_research_worker_state", None)
    if reader is None:
        command = _restart(root, project)
        raise ResearchAuthorityError(
            f"Verified producer required. Restart with {command}", restart_command=command
        )
    epoch, source, check, native, tree, git = reader()
    if (
        main.__file__ != str(epoch.root / "scripts/research_worker.py")
        or project != source.project
        or (root is not None and epoch.root != root)
    ):
        raise ResearchAuthorityError(
            "Source does not belong to this producer",
            restart_command=_restart(epoch.root, source.project, epoch.install),
        )
    return epoch, source, check, native, tree, git


@dataclass(frozen=True, slots=True, eq=False)
class ResearchSource:
    root: Path
    project: Project
    _epoch: Any

    @classmethod
    def open(cls, project_root: Path, *, project: Project) -> ResearchSource:
        _, source, _, _, _, _ = _state(project, project_root)
        source.check()
        # Source.open has no selected mode yet. Check the common decision and config closure.
        from .research_freeze import _source

        _source(source, source._git("rev-parse", "HEAD").strip(), "full")
        return source

    def check(self) -> None:
        epoch, source, check, _, _, _ = _state(self.project, self.root)
        if self is not source or self._epoch is not epoch:
            raise ResearchAuthorityError("Unissued producer source")
        try:
            check()
        except (ValueError, OSError, AttributeError, TypeError, ImportError, KeyError) as exc:
            command = _restart(epoch.root, self.project, epoch.install)
            raise ResearchAuthorityError(
                f"{exc}. Restart with {command}", restart_command=command
            ) from exc

    def _git(self, *args: str) -> str:
        *_, git = _state(self.project, self.root)
        try:
            return git(self.root, *args).decode()
        except (OSError, ValueError) as exc:
            raise ResearchAuthorityError(str(exc)) from exc

    @property
    def producer_scope(self) -> str:
        epoch, source, *_ = _state(self.project, self.root)
        if self is not source or self._epoch is not epoch:
            raise ResearchAuthorityError("Unissued producer source")
        return epoch.producer_scope

    def decision_hashes(self, names: tuple[str, ...]) -> dict[str, str]:
        self.check()
        hashes = committed_tree(self, "HEAD", names)
        if set(hashes) != set(names) or self._git("status", "--porcelain", "--", *names):
            raise ResearchAuthorityError("Changed or missing accepted selection decision")
        return hashes

    def native(self, dataset) -> None:
        _, _, _, require, _, _ = _state(self.project, self.root)
        require(dataset, self)

    def __reduce_ex__(self, protocol):
        raise TypeError("ResearchSource is a process-local capability")


def current_source(project: str, supplied: ResearchSource | None) -> ResearchSource:
    if project not in {"churn", "activation"}:
        raise ResearchAuthorityError("Unknown research project")
    _, issued, _, _, _, _ = _state(cast(Project, project))
    if supplied is not None and supplied is not issued:
        raise ResearchAuthorityError("Unissued or foreign research source")
    issued.check()
    return issued


def bound_source(project: str, supplied: ResearchSource | None) -> ResearchSource | None:
    """Bind once at construction. Uninstrumented generic-engine tests verify at operation time."""
    if supplied is not None or getattr(sys.modules["__main__"], "_research_worker_state", None):
        return current_source(project, supplied)
    return None


def committed_tree(source: ResearchSource, commit: str, paths: tuple[str, ...]) -> dict[str, str]:
    _, _, _, _, tree, _ = _state(source.project, source.root)
    try:
        return tree(source.root, commit, paths)
    except (OSError, ValueError) as exc:
        raise ResearchAuthorityError(str(exc)) from exc
