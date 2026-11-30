"""Start the research worker. Use only the standard library until the run is authorized."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.machinery as machinery
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import tomllib
from types import CodeType, FunctionType, MappingProxyType, MethodType
from typing import Callable, Final, cast
from urllib.parse import unquote, urlsplit

PROJECT: Final = "activation"
_research_worker_state: Callable | None = None
_registered_fixture_adapter: Callable
DIST = "onboarding-health-score"
PACKAGES = ("activation", "saas_sim", "sim_diagnostics", "temporal_ml")
SCRIPT = "scripts/research_worker.py"


class ResearchAuthorityError(ValueError):
    """Report a startup failure before the project's exception classes can be imported."""


def _git(root, *args):
    # Read the index and Git objects from the selected worktree.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_NO_LAZY_FETCH"] = "1"
    result = subprocess.run(
        ["git", "--no-replace-objects", "--no-optional-locks", "-C", root, *args],
        capture_output=True,
        env=env,
    )
    if result.returncode:
        raise ResearchAuthorityError(f"Cannot verify committed Git evidence: {args[0]}")
    return result.stdout


def _regular(path):
    if path != path.resolve() or not path.is_file():
        raise ResearchAuthorityError(f"Expected literal regular source: {path}")
    return path.read_bytes()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _tree(root, commit, paths):
    """Compare the file bytes with their Git blob IDs without converting line endings."""
    algorithm = _git(root, "rev-parse", "--show-object-format").decode().strip()
    members = {}
    for entry in _git(root, "ls-tree", "-rz", commit, "--", *paths).decode().split("\0"):
        if not entry:
            continue
        meta, name = entry.split("\t", 1)
        if name.startswith(("src/", "configs/")) and Path(name).suffix in {".md", ".rst"}:
            continue
        mode, kind, blob = meta.split()
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ResearchAuthorityError(f"Expected committed regular source: {name}")
        data = _regular(root / name)
        if hashlib.new(algorithm, f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
            raise ResearchAuthorityError(f"Working bytes differ from committed source: {name}")
        members[name] = _sha(data)
    return members


def _installed_roots(root, install, tree):
    matches = list(metadata.distributions(name=DIST))
    if len(matches) != 1:
        raise ResearchAuthorityError("Expected exactly one native owning distribution")
    dist = matches[0]
    if dist.metadata["Name"] != DIST:
        raise ResearchAuthorityError("Installed distribution metadata names a different owner")
    if tomllib.loads(_regular(root / "pyproject.toml").decode())["project"]["name"] != DIST:
        raise ResearchAuthorityError("Checkout declares a different distribution")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    editable = direct.get("dir_info", {}).get("editable") is True
    if editable != (install == "editable"):
        raise ResearchAuthorityError("Distribution installation kind differs")
    if editable:
        url = urlsplit(direct["url"])
        if url.scheme != "file" or url.netloc or Path(unquote(url.path)) != root:
            raise ResearchAuthorityError("Editable distribution belongs to another checkout")
    if not editable:
        if any(Path(entry).resolve().is_relative_to(root) for entry in sys.path):
            raise ResearchAuthorityError("Wheel search path contains the source checkout")
        declared = {
            str(f)
            for f in dist.files or ()
            if f.parts[0] in PACKAGES and f.suffix not in {".md", ".rst", ".pyc"}
        }
        expected_members = {k.removeprefix("src/") for k in tree if k.startswith("src/")}
        if declared != expected_members:
            raise ResearchAuthorityError(
                "Installed distribution does not own the exact package manifest"
            )
    roots = {}
    for name in PACKAGES:
        expected = root / "src" / name if editable else Path(str(dist.locate_file(name)))
        if (
            not expected.is_dir()
            or expected != expected.resolve()
            or (not editable and expected.is_relative_to(root))
        ):
            raise ResearchAuthorityError(f"Unexpected installed package root: {name}")
        # Check every sys.path entry, including zip files, for another copy of the module.
        hits = [s for base in sys.path if (s := machinery.PathFinder.find_spec(name, [base]))]
        if any(s.origin != str(expected / "__init__.py") for s in hits):
            raise ResearchAuthorityError(f"Shadow or duplicate installed package: {name}")
        roots[name] = expected
    return roots


def _inventory(base):
    if base != base.resolve() or not base.is_dir():
        raise ResearchAuthorityError(f"Invalid package directory: {base}")
    result = {}
    for p in base.rglob("*"):
        if p.is_symlink():
            raise ResearchAuthorityError(f"Symbolic link in package tree: {p}")
        if p.is_dir():
            continue
        if p.suffix in {".md", ".rst"}:
            continue
        if p.parent.name == "__pycache__" and p.suffix == ".pyc":
            if Path(importlib.util.source_from_cache(str(p))).is_file():
                continue  # This worker uses its own cache, so Python won't load that bytecode.
        if p.suffix not in {".py", ".yaml"}:
            raise ResearchAuthorityError(f"Unknown scientific package member: {p}")
        result[p.relative_to(base).as_posix()] = _sha(_regular(p))
    return result


def _check_spec(spec, name, path):
    package = path.name == "__init__.py"
    locations = [str(path.parent)] if package else None
    if (
        spec is None
        or spec.name != name
        or spec.origin != str(path)
        or type(spec.loader) is not machinery.SourceFileLoader
        or spec.loader.path != str(path)
        or spec.loader.name != name
        or (
            list(spec.submodule_search_locations)
            if spec.submodule_search_locations is not None
            else None
        )
        != locations
    ):
        raise ResearchAuthorityError(f"Unexpected loader, origin or package path: {name}")


def _origins(roots, files):
    origins = {}
    for pkg, relative, _ in files:
        p = Path(relative)
        if p.suffix != ".py":
            continue
        parts = p.parent.parts if p.name == "__init__.py" else p.with_suffix("").parts
        name = ".".join((pkg, *parts))
        path = roots[pkg] / p
        parent = None if not parts else [str(roots[pkg].joinpath(*parts[:-1]))]
        # Query the import finders directly. find_spec(name) would import the parent package.
        spec = None
        for finder in sys.meta_path:
            spec = finder.find_spec(name, parent, None)
            if spec is not None:
                break
        _check_spec(spec, name, path)
        origins[name] = path
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] not in roots:
            continue
        if name not in origins or module is None:
            raise ResearchAuthorityError(f"Unaccounted loaded module: {name}")
        path = origins[name]
        _check_spec(module.__spec__, name, path)
        if (
            module.__spec__ is None
            or module.__file__ != str(path)
            or module.__loader__ is not module.__spec__.loader
            or getattr(module, "__path__", None) != module.__spec__.submodule_search_locations
        ):
            raise ResearchAuthorityError(f"Loaded module binding changed: {name}")
        if path.name == "__init__.py" and list(module.__path__) != [str(path.parent)]:
            raise ResearchAuthorityError(f"Loaded package path changed: {name}")
    return tuple(sorted(origins.items()))


@dataclass(frozen=True, slots=True)
class _ObservedSource:
    roots: tuple
    files: tuple
    origins: tuple
    bootstrap: bytes


@dataclass(frozen=True, slots=True)
class ExecutionEpoch:
    pid: int
    root: Path
    install: str
    cache: str
    observed: _ObservedSource
    producer_scope: str

    def __reduce_ex__(self, protocol):
        raise TypeError("A producer epoch is process-local")


def _snapshot(root, install, cache):
    if (
        not sys.flags.isolated
        or not sys.flags.dont_write_bytecode
        or not sys.dont_write_bytecode
        or sys.pycache_prefix != cache
        or any(Path(cache).iterdir())
    ):
        raise ResearchAuthorityError("Isolated, bytecode-disabled worker required")
    if root != root.resolve() or _git(root, "rev-parse", "--show-toplevel").decode().strip() != str(
        root
    ):
        raise ResearchAuthorityError("Expected absolute exact owning Git top level")
    paths = [SCRIPT, *(f"src/{p}" for p in PACKAGES)]
    excluded = [f":(exclude,glob)src/**/*.{ext}" for ext in ("md", "rst")]
    if _git(root, "status", "--porcelain", "--untracked-files=all", "--", *paths, *excluded):
        raise ResearchAuthorityError("Uncommitted producer source")
    tree = _tree(root, "HEAD", paths)
    if SCRIPT not in tree or Path(__file__) != root / SCRIPT:
        raise ResearchAuthorityError("Expected the registered committed owning bootstrap")
    bootstrap = _regular(root / SCRIPT)
    if _sha(bootstrap) != tree[SCRIPT]:
        raise ResearchAuthorityError("Changed bootstrap")
    roots = _installed_roots(root, install, tree)
    files: list[tuple[str, str, str]] = []
    for package, location in roots.items():
        prefix = f"src/{package}/"
        expected = {k[len(prefix) :]: v for k, v in tree.items() if k.startswith(prefix)}
        if "__init__.py" not in expected or _inventory(location) != expected:
            raise ResearchAuthorityError(
                f"Installed package differs from committed tree: {package}"
            )
        if location != root / prefix and _inventory(root / prefix) != expected:
            raise ResearchAuthorityError(f"Unaccounted checkout package files: {package}")
        files.extend((package, k, v) for k, v in sorted(expected.items()))
    origins = _origins(roots, files)
    return _ObservedSource(tuple(roots.items()), tuple(files), origins, bootstrap)


def _observe(root, install, cache):
    try:
        return _snapshot(root, install, cache)
    except ResearchAuthorityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
        raise ResearchAuthorityError(f"Cannot verify installed producer: {exc}") from exc


# The startup record names the callable to inspect and the definition it must match.
# Aliases of a nested issuer must point to the same function object.
_REGISTERED = "activation._registered_worker"
_ISSUER = "activation.research"
_PIT = "temporal_ml.pit"
_NATIVE_DEFINITIONS = MappingProxyType(
    {
        **{
            (module, name): name
            for module, names in (
                (
                    _REGISTERED,
                    (
                        "_tables",
                        "_source_for",
                        "_originals",
                        "dispatch",
                        "NativeAdapter.__post_init__",
                        "NativeAdapter.lookup",
                        "NativeAdapter.construct",
                    ),
                ),
                ("activation._fixture_metadata", ("capture",)),
                (
                    "activation._fixture_owner",
                    ("load_owner", "_locate", "_capture_inputs", "_verify_checkout", "bind"),
                ),
                ("activation._research_fixture", ("hand_tables",)),
                ("activation.modeling", ("activation_contract",)),
                ("activation.features", ("build_features",)),
                (
                    "temporal_ml._research_stages",
                    ("_LiveAdapter.construct", "_EpochFixtureChannel.__post_init__"),
                ),
                (_PIT, ("PITLoader.__init__",)),
                ("temporal_ml.dataset", ("DevelopmentDataset.__init__",)),
            )
            for name in names
        },
        (_ISSUER, "open_native_development"): "_issuer.<locals>.open_native_development",
        (_ISSUER, "require_native_development"): "_issuer.<locals>.require_native_development",
        (_ISSUER, "_registered_native"): "_issuer.<locals>.registered",
    }
)
_NATIVE_ALIASES = MappingProxyType(
    {
        (_ISSUER, "DevelopmentDataset.__init__"): (
            "temporal_ml.dataset",
            "DevelopmentDataset.__init__",
        ),
        (_ISSUER, "features.build_features"): ("activation.features", "build_features"),
        (_REGISTERED, "_HAND_TABLES"): ("activation._research_fixture", "hand_tables"),
        (_REGISTERED, "_LOAD_OWNER"): ("activation._fixture_owner", "load_owner"),
        (_REGISTERED, "_REGISTERED_NATIVE"): (_ISSUER, "_registered_native"),
        (_REGISTERED, "_OPEN_NATIVE"): (_ISSUER, "open_native_development"),
        (_REGISTERED, "_CONTRACT"): ("activation.modeling", "activation_contract"),
        (_REGISTERED, "_CAPTURE"): ("activation._fixture_metadata", "capture"),
        (_REGISTERED, "_BIND"): ("activation._fixture_owner", "bind"),
        (_REGISTERED, "_LOCATE"): ("activation._fixture_owner", "_locate"),
    }
)


def _native_bindings():
    adapter = sys.modules[_REGISTERED]
    pit_class = vars(sys.modules[_PIT])["PITLoader"]
    if (
        type(pit_class) is not type
        or (pit_class.__module__, pit_class.__qualname__) != (_PIT, "PITLoader")
        or vars(adapter)["PITLoader"] is not pit_class
        or vars(adapter)["_LOADER_CLASS"] is not pit_class
    ):
        raise ResearchAuthorityError("Changed designated PIT loader class")
    values = {}
    for module, slot in (*_NATIVE_DEFINITIONS, *_NATIVE_ALIASES):
        value = sys.modules[module]
        for member in slot.split("."):
            value = vars(value)[member]
        values[module, slot] = value
    return values


def _verify_native_functions(observed, bindings):
    """Check that each named callable matches its expected definition in the installed package."""
    if bindings.keys() != _NATIVE_DEFINITIONS.keys() | _NATIVE_ALIASES.keys() or any(
        bindings[alias] is not bindings[original] for alias, original in _NATIVE_ALIASES.items()
    ):
        raise ResearchAuthorityError("Changed designated native callable alias or inventory")
    paths = dict(observed.origins)
    digests = {(pkg, relative): checksum for pkg, relative, checksum in observed.files}
    roots = dict(observed.roots)
    compiled = {}
    for (module, slot), qualname in _NATIVE_DEFINITIONS.items():
        fn = bindings[module, slot]
        if (
            type(fn) is not FunctionType
            or fn.__module__ != module
            or fn.__qualname__ != qualname
            or fn.__globals__ is not vars(sys.modules[module])
            or module not in paths
        ):
            raise ResearchAuthorityError(f"Changed designated native callable at {module}.{slot}")
        path = paths[module]
        pkg = module.partition(".")[0]
        if path not in compiled:
            source = _regular(path)
            if _sha(source) != digests[pkg, path.relative_to(roots[pkg]).as_posix()]:
                raise ResearchAuthorityError("Installed native callable source changed")
            nested = [compile(source, str(path), "exec", dont_inherit=True)]
            originals = {}
            while nested:
                code = nested.pop()
                originals[code.co_qualname] = code
                nested.extend(c for c in code.co_consts if isinstance(c, CodeType))
            compiled[path] = originals
        if fn.__code__.co_filename != str(path) or compiled[path].get(qualname) != fn.__code__:
            raise ResearchAuthorityError("Changed installed native callable code")


def _main(args):
    global _research_worker_state, _registered_fixture_adapter
    if any(name.partition(".")[0] in PACKAGES for name in sys.modules):
        raise ResearchAuthorityError("Owned modules already loaded before isolated startup")
    with tempfile.TemporaryDirectory(prefix="research-bytecode-") as cache:
        sys.pycache_prefix = cache
        observed = _observe(args.project_root, args.install, cache)
        if args.fixture != "synthetic":
            raise ResearchAuthorityError(
                "Select the registered synthetic fixture; research coordination is pending"
            )
        registered = args.action.startswith("registered-")
        if registered and args.receipt is not None:
            raise ResearchAuthorityError("The fixed fixture action has no receipt argument")
        channel = None

        class RegisteredEpoch(ExecutionEpoch):
            __slots__ = ()

            @property
            def registered_fixture_channel(self):
                if self is not epoch or os.getpid() != epoch.pid or channel is None:
                    raise ResearchAuthorityError("Unbound or foreign registered fixture epoch")
                return channel

        def bind_once(value):
            nonlocal channel
            if channel is not None:
                raise ResearchAuthorityError("Registered fixture channel already bound")
            channel = value

        epoch_type = RegisteredEpoch if registered else ExecutionEpoch
        epoch = epoch_type(
            os.getpid(), args.project_root, args.install, cache, observed, "native_hand_fixture"
        )

        def check():
            if (
                os.getpid() != epoch.pid
                or _observe(epoch.root, epoch.install, cache) != epoch.observed
            ):
                raise ResearchAuthorityError("The process or its scientific source epoch changed")

        from activation import research
        from temporal_ml._research_source import ResearchSource

        native_check = research.require_native_development

        def state():
            return epoch, source, check, native_check, _tree, _git

        if registered:
            from activation._registered_worker import NativeAdapter
            from temporal_ml._research_stages import _EpochFixtureChannel

            check()
            bindings = _native_bindings()
            _verify_native_functions(observed, bindings)
            bindings[_REGISTERED, "_originals"]()
            native_check = bindings[_ISSUER, "require_native_development"]
            token, adapter = object(), NativeAdapter(epoch, cast(FunctionType, state), args.action)

            def endpoint():
                return token, adapter

            bind_once(
                _EpochFixtureChannel(
                    token,
                    cast(FunctionType, endpoint),
                    adapter,
                    cast(MethodType, adapter.lookup),
                    cast(MethodType, adapter.construct),
                )
            )
        source = ResearchSource(epoch.root, PROJECT, epoch)
        if registered:
            _registered_fixture_adapter = endpoint
        _research_worker_state = state
        source.check()
        research._dispatch(args, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--install", choices=("editable", "wheel"), required=True)
    parser.add_argument(
        "--action",
        choices=(
            "capture",
            "verify",
            "research",
            "registered-prepare",
            "registered-bind",
            "registered-preflight",
            "registered-driver",
        ),
        required=True,
    )
    parser.add_argument("--fixture", choices=("synthetic",))
    parser.add_argument("--receipt")
    args = parser.parse_args()
    try:
        _main(args)
    except ResearchAuthorityError as exc:
        command = [
            sys.executable,
            "-I",
            "-B",
            str(args.project_root / SCRIPT),
            "--project-root",
            str(args.project_root),
            "--install",
            args.install,
            "--action",
            "research",
        ]
        parser.exit(2, f"ResearchAuthorityError: {exc}. Restart with {shlex.join(command)}\n")
