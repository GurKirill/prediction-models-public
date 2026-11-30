"""One-shot edge admission for the registered fixture driver. No project imports."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from inspect import getattr_static
import os
import sys
from threading import RLock, get_ident
from types import CodeType, FrameType, FunctionType, GetSetDescriptorType, MethodType
from typing import Any, NoReturn, cast
from weakref import WeakKeyDictionary, ref

from ._research_source import ResearchAuthorityError
from ._stage_context import digest
from ._stage_records import AttemptCounts


def _ordinary(receiver, name, *args, **kwargs):
    return getattr(receiver, name)(*args, **kwargs)


_ACTIVE_SOURCES: dict = {}
_SOURCE_LOCK = RLock()


# An instance carries no dispatch authority. Its registry entry survives driver revocation.
_BOUND: WeakKeyDictionary = WeakKeyDictionary()


def _mark(receiver, owner):
    with _SOURCE_LOCK:
        _BOUND[receiver] = ref(owner)


def _owner(receiver):
    engine = getattr(receiver, "_engine", receiver)
    dataset = getattr(engine, "dataset", engine)
    with _SOURCE_LOCK:
        for obj in (engine, dataset):
            binding = _BOUND.get(obj)
            if binding is not None:
                driver = binding()
                if driver is None:
                    failure = getattr(obj, "_registered_failure", None)
                    if failure is not None:
                        raise failure
                    raise ResearchAuthorityError("Registered instance is revoked")
                return driver
        source = getattr(engine, "_source", None)
        if source is not None and engine is not dataset:
            return _ACTIVE_SOURCES.get(source)
    return None


_EDGES = {
    "dev-preflight": {"preflight"},
    "ordinary": {"run_main", "select_families", "treatments", "export_research_origins"},
    "fixture-research-driver": {
        "run_main",
        "select_families",
        "treatments",
        "export_research_origins",
    },
    "preflight": {"resolve"},
    "run_main": {"_study", "_read", "_parent_fit", "_evaluate"},
    "_study": {"_fit", "_read"},
    "_parent_fit": {"_fit"},
    "_read": {"resolve"},
    "treatments": {"_screen_and_confirm"},
    "_screen_and_confirm": {"_method_path"},
    "_method_path": {"fit_treatment", "evaluate_outer"},
    "fit_treatment": {"_read", "_fit", "_parent_fit"},
    "evaluate_outer": {"_read", "_evaluate"},
}


_COMPONENTS = {
    "temporal_ml.dataset.DevelopmentDataset": "dataset",
    "temporal_ml.training.NestedEngine": "engine",
    "temporal_ml.selection.SelectionRun": "selection",
}
_METHODS: dict = {}


_MISSING = object()


def _has_bound_method(receiver, name, function):
    """Inspect the effective binding without invoking application descriptors."""
    declared = getattr_static(receiver, name, None)
    storage = getattr_static(receiver, "__dict__", _MISSING)
    if storage is not _MISSING:
        if type(storage) is not GetSetDescriptorType:
            return False
        shadow = dict.get(storage.__get__(receiver), name, _MISSING)
        if shadow is not _MISSING:
            return (
                declared is shadow
                and type(shadow) is MethodType
                and shadow.__self__ is receiver
                and shadow.__func__ is function
            )
    return declared is function


@dataclass(frozen=True)
class _Method:
    name: str
    role: str
    implementation: tuple
    nested: tuple
    callback_path: tuple

    def bound(self, receiver):
        original = self.implementation[0][0]
        if not _has_bound_method(receiver, self.name, original) or any(
            fn.__code__ is not code for fn, code in self.implementation
        ):
            raise ResearchAuthorityError("Changed registered callee")
        return MethodType(original, receiver)

    def admits_site(self, site, edge):
        # Walk only the declared direct invocation path, ending at this exact guard frame.
        # A same-thread hook on the stack has a different immediate caller or call path.
        if site is None or site.f_locals.get("_child") is not edge.issuer:
            return False
        if any(site.f_code is code for code in self.nested):
            if site.f_code.co_name == "objective":
                trial = site.f_locals["trial"]
                site = site.f_back
                if site is None or site.f_locals.get("trial") is not trial:
                    return False
                objective = site.f_locals.get("func")
                for code in self.callback_path:
                    if site is None or site.f_code is not code:
                        return False
                    site = site.f_back
                if site is None or site.f_locals.get("objective") is not objective:
                    return False
            else:
                site = site.f_back
        for _, code in reversed(self.implementation[1:]):
            if site is None or site.f_code is not code:
                return False
            site = site.f_back
        return site is edge.activation


@dataclass(eq=False)
class _Edge:
    parent: object
    receiver: object
    name: str
    args: tuple
    kwargs: dict
    callee: _Method
    activation: FrameType | None = None
    issuer: Any = None

    def issued_from(self, caller: FrameType) -> bool:
        return (
            self.issuer is not None
            and caller.f_code is self.issuer.__code__
            and caller.f_locals.get("edge") is self
            and self.callee.admits_site(caller.f_back, self)
        )


def _guarded(method, *, callback_path=()):
    """A bound call gets a new child issuer only upon consumption of its exact edge."""

    @wraps(method)
    def enter(self, *args, **kwargs):
        if "_child" in kwargs:
            raise ResearchAuthorityError("An application caller cannot supply a child dispatcher")
        edge = kwargs.pop("_registered_edge", None)
        driver = _owner(self)
        if driver is None:
            if edge is not None:
                raise ResearchAuthorityError("Foreign registered receiver")
            return method(self, *args, **kwargs)
        driver.consume(edge, self, method.__name__, args, kwargs)

        def child(receiver, name, *values, **named):
            return driver.call(edge, receiver, name, values, named)

        edge.activation, edge.issuer = sys._getframe(), child
        try:
            return method(self, *args, **kwargs, _child=child)
        finally:
            edge.activation = edge.issuer = None
            driver.leave(edge)

    component, name = method.__qualname__.rsplit(".", 1)
    role = _COMPONENTS[f"{method.__module__}.{component}"]
    body = method
    wrapper = cast(FunctionType, enter)
    implementation = [(wrapper, wrapper.__code__), (body, body.__code__)]
    while hasattr(body, "__wrapped__"):
        body = body.__wrapped__
        implementation.append((body, body.__code__))
    nested = tuple(
        code
        for code in body.__code__.co_consts
        if isinstance(code, CodeType) and "_child" in code.co_freevars
    )
    key = (role, name)
    if key in _METHODS:
        raise ResearchAuthorityError("Duplicate registered method declaration")
    _METHODS[key] = _Method(name, role, tuple(implementation), nested, callback_path)
    return enter


def _unregistered(method):
    @wraps(method)
    def enter(self, *args, **kwargs):
        owner = _owner(self)
        if owner is not None:
            owner.deny()
        return method(self, *args, **kwargs)

    return enter


class _Driver:
    def __init__(self, handle, operation, *, registration=None, stage_input=None):
        self.registration, self.stage_input = registration, stage_input
        self.handle, self.operation = handle, operation
        self.pid, self.thread = os.getpid(), get_ident()
        self.lock = RLock()
        self.dataset: Any = None
        self.engine: Any = None
        self.selection: Any = None
        self.source: Any = None
        self.construction: tuple | None = None
        self.root = object()
        self.root_activation: FrameType | None = None
        self.stack: list = []
        self.capture: Any = None
        self.pending: _Edge | None = None
        self.used = self.closed = self.uncertain = False
        self.failure: ResearchAuthorityError | None = None
        self.occurrences: Counter = Counter()
        self.local: Counter = Counter()
        self.last_events: list = []

    def deny(self) -> NoReturn:
        if self.failure is not None:
            raise self.failure
        raise ResearchAuthorityError("Scientific call has no matching registered driver step")

    def check(self):
        if (
            self.failure is not None
            or self.closed
            or (self.pid, self.thread) != (os.getpid(), get_ident())
        ):
            self.deny()

    def bind_source(self, source):
        # The fixed native adapter calls this before entering its factory.
        self.check()
        with _SOURCE_LOCK:
            if self.source is not None or source in _ACTIVE_SOURCES:
                self.deny()
            self.source = source
            _ACTIVE_SOURCES[source] = self

    def bind_dataset(self, dataset):
        with self.lock:
            self.check()
            if self.dataset is not None or _owner(dataset) is not None:
                self.deny()
            self.dataset = dataset
            _mark(dataset, self)

    def bind_engine(self, engine):
        self.check()
        if self.engine is not None or engine.dataset is not self.dataset:
            self.deny()
        self.engine = engine
        _mark(engine, self)

    @contextmanager
    def constructing(self, role):
        self.check()
        if self.construction is not None or getattr(self, role) is not None:
            self.deny()
        self.construction = (role, object())
        try:
            yield self.construction[1]
        finally:
            self.construction = None

    def consume_construction(self, role, token):
        self.check()
        if (
            self.construction is None
            or self.construction[0] != role
            or self.construction[1] is not token
        ):
            self.deny()
        self.construction = None

    def consume(self, edge, receiver, name, args, kwargs):
        with self.lock:
            self.check()
            if not isinstance(edge, _Edge):
                self.deny()
            if (
                edge is not self.pending
                or not self.stack
                or edge.parent is not self.stack[-1]
                or edge.receiver is not receiver
                or edge.name != name
                or len(args) != len(edge.args)
                or any(a is not b for a, b in zip(args, edge.args, strict=True))
                or kwargs.keys() != edge.kwargs.keys()
                or any(v is not edge.kwargs[k] for k, v in kwargs.items())
            ):
                self.deny()
            self.pending = None
            self.stack.append(edge)

    def leave(self, edge):
        with self.lock:
            if edge is self.root:
                self.root_activation = None
            if self.stack.pop() is not edge:
                self.deny()

    def call(self, parent: object, receiver, name: str, args: tuple, kwargs: dict):
        with self.lock:
            self.check()
            caller = sys._getframe(1)
            if not self.stack or self.stack[-1] is not parent or self.pending is not None:
                self.deny()
            if parent is self.root:
                if caller is not self.root_activation:
                    self.deny()
                source = self.operation
            else:
                if not isinstance(parent, _Edge) or not parent.issued_from(caller):
                    self.deny()
                source = parent.name
            role = next((r for r in _COMPONENTS.values() if getattr(self, r) is receiver), None)
            callee = _METHODS.get((role, name))
            if name not in _EDGES.get(source, ()) or callee is None:
                self.deny()
            method = callee.bound(receiver)
            edge = _Edge(parent, receiver, name, args, kwargs.copy(), callee)
            self.pending = edge
        try:
            result = method(*args, **kwargs, _registered_edge=edge)
            if self.pending is edge:
                raise ResearchAuthorityError(
                    "Registered callee returned without consuming its edge"
                )
            return result
        finally:
            with self.lock:
                self.pending = None

    def _start(self, operation, target, grant):
        # The coordinator owns the winning claim and issues the grant after active checks.
        from ._research_stages import _root_allowed

        with self.lock:
            self.check()
            if self.used or self.operation != operation:
                self.deny()
            caller = sys._getframe(1)
            if (
                caller.f_code is not _ROOT_METHODS[operation][1]
                or caller.f_locals.get("self") is not self
                or not _root_allowed(grant, self, operation, target, caller.f_back)
            ):
                self.deny()
            self.root_activation = caller
            self.used = True
            self.stack.append(self.root)

    def preflight(self, grant=None):
        self._start("dev-preflight", self.dataset, grant)
        try:
            return self.call(self.root, self.dataset, "preflight", (), {"purpose": "selection"})
        finally:
            self.leave(self.root)

    def exercise(self, selection, grant=None):
        self._start("fixture-research-driver", selection, grant)
        self.selection = selection
        try:
            main = self.call(self.root, self.engine, "run_main", (), {})
            self.call(self.root, selection, "select_families", (main,), {})
            if (selection._project, selection._world) == ("churn", "A"):
                self.call(self.root, selection, "treatments", (), {})
            self.call(self.root, selection, "export_research_origins", (), {})
        finally:
            self.leave(self.root)

    def ordinary(self, selection, grant=None):
        self._start("ordinary", selection, grant)
        self.selection = selection
        try:
            main = self.call(self.root, self.engine, "run_main", (), {})
            families = self.call(self.root, selection, "select_families", (main,), {})
            treatment = None
            if (selection._project, selection._world) == ("churn", "A"):
                treatment = self.call(self.root, selection, "treatments", (), {})
            origins = self.call(self.root, selection, "export_research_origins", (), {})
            method, code = _ORDINARY_TERMINAL
            if method.__code__ is not code or not _has_bound_method(self, "_terminal", method):
                self.deny()
            return method(self, main, families, treatment, origins)
        finally:
            self.leave(self.root)

    def _terminal(self, main, families, treatment, origins):
        from ._research_stages import _PUBLISHER, publication

        publish, code = _PUBLISHER
        if publication.publish is not publish or publish.__code__ is not code:
            self.deny()

        self.check()
        caller = sys._getframe(1)
        cap = self.capture
        if (
            cap is None
            or cap.terminal_used
            or self.operation != "ordinary"
            or self.stack != [self.root]
            or caller is not self.root_activation
            or caller.f_code is not _ROOT_METHODS["ordinary"][1]
            or caller.f_locals["selection"] is not self.selection
        ):
            self.deny()
        cap.terminal_used = True
        try:
            return publish(self, main, families, treatment, origins)
        except ResearchAuthorityError:
            raise
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            raise ResearchAuthorityError(
                "Invalid ordinary publication evidence",
                evidence={
                    "operation": "ordinary",
                    "validation_cause": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    def write(self, transition, action, *, coordinates=None, observed=None):
        self.check()
        try:
            return action()
        except Exception as exc:
            self.uncertain = True
            verified = {}
            if self.registration is not None:
                try:
                    status = self.handle._store.inspect_stage(self.registration, self.stage_input)
                    if status is not None:
                        verified = {
                            "verified_counts": asdict(status.counts),
                            "verified_prefix": [
                                (e.sequence, e.attempt_id, e.transition) for e in status.events
                            ],
                        }
                except Exception as read_error:
                    verified = {"prefix_read_error": f"{type(read_error).__name__}: {read_error}"}
            error = ResearchAuthorityError(
                "Registered stage storage failure",
                evidence={
                    **verified,
                    "transition": transition,
                    "stage_operation": self.operation,
                    "coordinates": coordinates or {},
                    "write_uncertain": True,
                    "acknowledged_prefix": self.last_events.copy(),
                    "physical_observation": observed,
                    "storage_cause": f"{type(exc).__name__}: {exc}",
                },
            )
            self.failure = error
            raise error from exc

    def event(self, attempt, transition, coordinates, observed=None):
        event = self.write(
            transition,
            lambda: self.handle.record(attempt, transition),
            coordinates={"attempt_id": attempt, **coordinates},
            observed=observed,
        )
        self.last_events.append((event.sequence, event.attempt_id, event.transition))

    def request_unit(self, coordinates):
        ordered = [
            coordinates[key]
            for key in (
                "phase",
                "parent",
                "fold",
                "family",
                "branch",
                "trial_or_ratio",
                "leg",
                "role",
            )
        ]
        coord_key = tuple(ordered)
        self.occurrences[coord_key] += 1
        attempt = digest(
            "registered-attempt", [self.handle.input_id, *ordered, self.occurrences[coord_key]]
        )
        self.event(attempt, "requested", coordinates)
        return attempt

    def reuse(self, coordinates):
        attempt = self.request_unit(coordinates)
        self.event(attempt, "reused", coordinates)
        self.local["reused"] += 1

    def start_unit(self, kind, coordinates):
        attempt = self.request_unit(coordinates)
        self.event(attempt, f"{kind}_started", coordinates)
        self.local[f"{kind}_started"] += 1
        return attempt

    def end_unit(self, attempt, coordinates, error):
        transition = "completed" if error is None else "failed"
        self.local[transition] += 1
        if self.failure is None:
            observed = None if error is None else f"{type(error).__name__}: {error}"
            self.event(attempt, transition, coordinates, observed)

    def counts(self):
        starts = self.local["optimizer_started"] + self.local["backend_started"]
        return AttemptCounts(requested=starts + self.local["reused"], **self.local)

    def close(self):
        with self.lock:
            self.closed = True
            if self.failure is not None:
                for receiver in (self.dataset, self.engine):
                    if receiver is not None:
                        receiver._registered_failure = self.failure
            with _SOURCE_LOCK:
                if self.source is not None and _ACTIVE_SOURCES.get(self.source) is self:
                    del _ACTIVE_SOURCES[self.source]
            self.capture = self.source = self.registration = self.stage_input = None
            self.occurrences.clear()
            self.last_events.clear()
            self.dataset = self.engine = self.selection = self.handle = self.pending = None


_ORDINARY_TERMINAL = (_Driver._terminal, _Driver._terminal.__code__)

_ROOT_METHODS = {
    "ordinary": (_Driver.ordinary, _Driver.ordinary.__code__),
    "dev-preflight": (_Driver.preflight, _Driver.preflight.__code__),
    "fixture-research-driver": (_Driver.exercise, _Driver.exercise.__code__),
}


def _bound_root(driver, operation):
    method, code = _ROOT_METHODS[operation]
    if method.__code__ is not code or not _has_bound_method(driver, code.co_name, method):
        raise ResearchAuthorityError("Changed registered root")
    return method.__get__(driver)
