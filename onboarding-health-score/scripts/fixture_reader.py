"""Read the temporary onboarding fixture using its pinned wheel."""

import hashlib
import importlib.machinery as machinery
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import sysconfig
import tempfile

PACKAGES = ("activation", "temporal_ml", "saas_sim", "sim_diagnostics")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(path):
    require(path == path.resolve() and path.is_file(), "Invalid literal detached file")
    return path.read_bytes()


def checksum(path):
    return hashlib.sha256(regular(path)).hexdigest()


def spec_check(spec, name, path):
    locations = [str(path.parent)] if path.name == "__init__.py" else None
    require(
        spec is not None
        and spec.name == name
        and spec.origin == str(path)
        and type(spec.loader) is machinery.SourceFileLoader
        and spec.loader.name == name
        and spec.loader.path == str(path)
        and spec.submodule_search_locations == locations,
        "Unexpected detached source loader or origin",
    )


def verify(pin, cache, loaded):
    prefix = Path(sys.prefix)
    require(
        sys.flags.isolated
        and sys.flags.dont_write_bytecode
        and sys.dont_write_bytecode
        and sys.pycache_prefix == cache
        and not list(Path(cache).iterdir()),
        "Invalid detached startup",
    )
    launcher = prefix / "fixture_reader.py"
    require(
        Path(__file__) == launcher and checksum(launcher) == pin["launcher"],
        "Unexpected detached launcher",
    )
    require(
        checksum(prefix / "activation-fixture-owner.json") == pin["owner_locator"],
        "Detached fixture owner locator differs",
    )
    site = Path(sysconfig.get_path("purelib"))
    require(str(site) == pin["site"] and site == site.resolve(), "Unexpected detached installation")
    dists = list(metadata.distributions(name="onboarding-health-score"))
    require(
        len(dists) == 1
        and dists[0].metadata["Name"] == "onboarding-health-score"
        and not json.loads(dists[0].read_text("direct_url.json") or "{}")
        .get("dir_info", {})
        .get("editable"),
        "Detached reader requires its provisioned wheel",
    )
    declared = {
        str(item)
        for item in (dists[0].files or ())
        if item.parts[0] in PACKAGES and item.suffix not in {".md", ".rst", ".pyc"}
    }
    require(declared == set(pin["files"]), "Unexpected detached distribution manifest")
    allowed = (machinery.BuiltinImporter, machinery.FrozenImporter, machinery.PathFinder)
    require(tuple(sys.meta_path) == allowed, "Unexpected detached meta-path finder")
    paths = {}
    disk = {}
    for pkg in PACKAGES:
        base = site / pkg
        hits = (machinery.PathFinder.find_spec(pkg, [entry]) for entry in sys.path)
        require(
            all(hit is None or hit.origin == str(base / "__init__.py") for hit in hits),
            "Additional detached package provider",
        )
        require(base.is_dir() and base == base.resolve(), "Unexpected detached package")
        for path in base.rglob("*"):
            require(not path.is_symlink(), "Symbolic link in detached package")
            if path.is_dir() or path.suffix in {".md", ".rst"}:
                continue
            if path.suffix == ".pyc" and path.parent.name == "__pycache__":
                continue
            disk[path.relative_to(site).as_posix()] = checksum(path)
            if path.suffix != ".py":
                continue
            rel = path.relative_to(site)
            name = ".".join(
                rel.parent.parts if path.name == "__init__.py" else rel.with_suffix("").parts
            )
            parent = None if "." not in name else [str(site.joinpath(*name.split(".")[:-1]))]
            for finder in sys.meta_path:
                found = finder.find_spec(name, parent, None)
                if found is not None:
                    require(finder is machinery.PathFinder, "Unexpected detached finder")
                    spec_check(found, name, path)
                    break
            else:
                raise ValueError("Missing detached module spec")
            paths[name] = path
    require(
        disk == pin["files"], "Detached package bytes differ from independently pinned inventory"
    )
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] not in PACKAGES:
            continue
        require(
            name in paths and type(module) is type(sys) and module.__name__ == name,
            "Unexpected loaded detached module",
        )
        path = paths[name]
        parent_name, _, member = name.rpartition(".")
        if parent_name:
            require(
                vars(sys.modules[parent_name]).get(member) is module,
                "Unexpected detached parent module binding",
            )
        spec_check(module.__spec__, name, path)
        assert module.__spec__ is not None
        require(
            module.__file__ == str(path)
            and module.__loader__ is module.__spec__.loader
            and getattr(module, "__path__", None) == module.__spec__.submodule_search_locations,
            "Changed detached module binding",
        )
        observed = (module, module.__spec__, module.__loader__)
        require(
            all(a is b for a, b in zip(loaded.setdefault(name, observed), observed, strict=True)),
            "Detached module replaced",
        )
    require(
        all(sys.modules.get(name) is record[0] for name, record in loaded.items()),
        "Detached module lost",
    )


def main():
    require(
        not any(name.partition(".")[0] in PACKAGES for name in sys.modules),
        "Owned modules already loaded before detached startup",
    )
    require(
        len(sys.argv) == 2
        and sys.argv[1] in ("read-preflight", "read-driver", "inspect-preflight", "inspect-driver"),
        "Expected one fixed detached fixture operation",
    )
    with tempfile.TemporaryDirectory(prefix="fixture-reader-bytecode-") as cache:
        sys.pycache_prefix = cache
        pin = json.loads(regular(Path(sys.prefix) / "fixture-reader-pin.json"))
        loaded: dict = {}
        verify(pin, cache, loaded)
        from activation._fixture_reader import inspect, render

        verify(pin, cache, loaded)
        result = inspect(sys.argv[1])
        verify(pin, cache, loaded)
        payload = render(result)
        verify(pin, cache, loaded)
        print(json.dumps(payload, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
