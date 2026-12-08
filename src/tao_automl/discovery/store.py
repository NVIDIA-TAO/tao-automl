# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable, auditable state for Discovery Mode.

The discovery controller has a different persistence problem from an ordinary
HPO run: hypotheses, source recipes, failed gates, and negative experiments
must remain queryable across many controller restarts.  This module therefore
uses a small versioned SQLite database instead of treating the LLM transcript
as state.

All scientific records are stored as canonical JSON with a SHA-256 digest.
Reusing an identifier with different content fails rather than silently
overwriting history.  Lifecycle fields (for example proposal status and stage
leases) are deliberately kept outside the immutable payload.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import secrets
import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tao_automl.discovery.secure_io import ensure_directory_nofollow

from tao_automl.discovery.evidence import (
    EvidenceRecord,
    contains_test_information,
    validate_evidence_provenance,
)
from tao_automl.discovery.leakage import (
    TEST_NAMESPACE_KEYS,
    TEST_PURPOSE_KEYS,
    TEST_PURPOSE_VALUES,
    contains_generic_scoped_measurement_text,
    contains_structured_result_payload,
    is_measurement_key,
    is_numeric_measurement_scalar,
    is_protocol_coordinate_key,
    is_test_data_payload_key,
    is_test_scope_key,
    is_test_scope_metadata_key,
    is_unit_test_metadata_mapping,
    mapping_declares_test_scope,
    mapping_has_nested_envelope_test_scope,
    normalize_structured_key,
)
from tao_automl.discovery.schema import (
    ExperimentResult,
    FinalTestPolicy,
    ProblemSpec,
    ProposalStatus,
    RecipeBundle,
    ResearchEvidencePacket,
    ResearchProposal,
    SplitPurpose,
    TrainerAdapterSpec,
    canonical_hash,
    canonical_json,
)


SCHEMA_VERSION = 1


_REVISION_TERMINATION_PREFIX = "final@execution-revision-"
_OPERATIONAL_ARTIFACT_KINDS = frozenset({
    "accounting_integrity_failure",
    "budget_exhaustion",
    "budget_overrun",
    "scheduler_nonallocation_settlement",
    "scheduler_terminal_usage_settlement",
    "operator_pending_retirement",
    "operator_repair_pending_retirement",
    "operator_evaluation_config_repair",
    "hpo_prior_usage_exclusion",
    "termination",
})


class StoreError(RuntimeError):
    """Base class for durable Discovery state errors."""


class StoreVersionError(StoreError):
    """The database was written by a newer, unsupported schema version."""


class ImmutableRecordError(StoreError):
    """An attempt was made to reuse an immutable identifier with new content."""


class DuplicateHypothesisError(StoreError):
    """A semantically repeated hypothesis lacks an evidence-driven difference."""


class TestMetricSelectionError(StoreError):
    """Final-test information attempted to cross a pre-final selection boundary."""

    __test__ = False


class SensitivePersistenceError(StoreError):
    """Credential material attempted to cross a durable state boundary."""


class StageClaimError(StoreError):
    """A stage lease was completed by somebody other than its current owner."""


class StageState(str, Enum):
    """Durable state of one idempotently claimed workflow stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ClaimDisposition(str, Enum):
    """Outcome of attempting to acquire a durable stage lease."""

    ACQUIRED = "acquired"
    ALREADY_OWNED = "already_owned"
    BUSY = "busy"
    ALREADY_COMPLETED = "already_completed"


@dataclass(frozen=True, slots=True)
class StageClaim:
    """Result of atomically trying to claim one idempotent workflow stage."""

    problem_id: str
    stage: str
    scope_id: str
    owner: str
    token: str | None
    attempt: int
    state: StageState
    disposition: ClaimDisposition
    lease_expires_at: str | None
    output_hash: str | None = None

    @property
    def acquired(self) -> bool:
        """Return whether this claim owns the stage lease."""
        return self.disposition in {
            ClaimDisposition.ACQUIRED,
            ClaimDisposition.ALREADY_OWNED,
        }


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One hash-chained mutation in the Discovery audit journal."""

    sequence: int
    occurred_at: str
    action: str
    entity_kind: str
    entity_id: str
    payload: Mapping[str, Any]
    previous_hash: str
    event_hash: str


_SCHEMA_SQL = """
CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE problems (
    problem_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    trainer_fingerprint TEXT,
    model_fingerprint TEXT,
    dataset_fingerprint TEXT,
    evaluator_fingerprint TEXT,
    source_revision TEXT,
    payload_json TEXT NOT NULL,
    selection_sealed INTEGER NOT NULL DEFAULT 0 CHECK (selection_sealed IN (0, 1)),
    selection_manifest_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE problem_splits (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    split_name TEXT NOT NULL,
    purpose TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    PRIMARY KEY (problem_id, split_name)
);

CREATE TABLE source_revisions (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    source_kind TEXT NOT NULL,
    source_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (problem_id, source_kind, source_id)
);

CREATE TABLE evidence (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    record_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    selection_eligible INTEGER NOT NULL CHECK (selection_eligible IN (0, 1)),
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, record_id)
);

CREATE TABLE proposals (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    proposal_id TEXT NOT NULL,
    generation_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    semantic_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    rejection_reason TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, proposal_id)
);
CREATE INDEX proposals_semantic_hash
    ON proposals(problem_id, semantic_hash);

CREATE TABLE recipes (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    recipe_id TEXT NOT NULL,
    proposal_id TEXT,
    content_hash TEXT NOT NULL,
    source_patch_plugin_hash TEXT NOT NULL,
    dependency_identity TEXT NOT NULL,
    parent_recipe_ids_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, recipe_id),
    FOREIGN KEY (problem_id, proposal_id)
        REFERENCES proposals(problem_id, proposal_id) ON DELETE RESTRICT
);

CREATE TABLE compatibility_edges (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    left_recipe_id TEXT NOT NULL,
    right_recipe_id TEXT NOT NULL,
    compatible INTEGER NOT NULL CHECK (compatible IN (0, 1)),
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, left_recipe_id, right_recipe_id),
    FOREIGN KEY (problem_id, left_recipe_id)
        REFERENCES recipes(problem_id, recipe_id) ON DELETE RESTRICT,
    FOREIGN KEY (problem_id, right_recipe_id)
        REFERENCES recipes(problem_id, recipe_id) ON DELETE RESTRICT,
    CHECK (left_recipe_id < right_recipe_id)
);

CREATE TABLE gate_results (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    recipe_id TEXT NOT NULL,
    gate_name TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, recipe_id, gate_name, attempt),
    FOREIGN KEY (problem_id, recipe_id)
        REFERENCES recipes(problem_id, recipe_id) ON DELETE RESTRICT
);

CREATE TABLE quarantined_observations (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    observation_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    contains_final_test INTEGER NOT NULL CHECK (contains_final_test IN (0, 1)),
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, observation_id)
);

CREATE TABLE experiments (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    experiment_id TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    split_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    selection_eligible INTEGER NOT NULL CHECK (selection_eligible IN (0, 1)),
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, experiment_id),
    FOREIGN KEY (problem_id, recipe_id)
        REFERENCES recipes(problem_id, recipe_id) ON DELETE RESTRICT
);
CREATE INDEX experiments_recipe_phase
    ON experiments(problem_id, recipe_id, phase);

CREATE TABLE promotions (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    promotion_id TEXT NOT NULL,
    generation_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, promotion_id)
);

CREATE TABLE generation_summaries (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    generation_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, generation_number)
);

CREATE TABLE final_confirmations (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    confirmation_id TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, confirmation_id),
    FOREIGN KEY (problem_id, recipe_id)
        REFERENCES recipes(problem_id, recipe_id) ON DELETE RESTRICT
);

CREATE TABLE artifacts (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    artifact_kind TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    selection_eligible INTEGER NOT NULL CHECK (selection_eligible IN (0, 1)),
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, artifact_kind, artifact_id)
);

CREATE TABLE budget_snapshots (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    snapshot_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, snapshot_id)
);

CREATE TABLE stage_claims (
    problem_id TEXT NOT NULL REFERENCES problems(problem_id) ON DELETE RESTRICT,
    stage TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    state TEXT NOT NULL,
    owner TEXT,
    claim_token TEXT,
    attempt INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT,
    input_hash TEXT NOT NULL,
    output_hash TEXT,
    failure_reason TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (problem_id, stage, scope_id)
);

CREATE TABLE audit_events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    occurred_at TEXT NOT NULL,
    action TEXT NOT NULL,
    entity_kind TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    previous_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL UNIQUE
);

CREATE TRIGGER audit_events_no_update
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit events are immutable');
END;

CREATE TRIGGER audit_events_no_delete
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit events are immutable');
END;
"""


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(value: dt.datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_time(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _checked_json_payload(payload: Any) -> tuple[str, str]:
    encoded = canonical_json(payload)
    return encoded, canonical_hash(payload)


class DiscoveryStore:
    """Versioned SQLite knowledge ledger for one or more discovery problems.

    A connection is opened per operation.  SQLite WAL plus ``BEGIN IMMEDIATE``
    gives controller processes an atomic compare-and-claim primitive while
    keeping status readers non-blocking.  The database is intended for a local
    or otherwise SQLite-safe filesystem, not a network filesystem with broken
    locking semantics.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        problem_id: str | None = None,
        clock: Callable[[], dt.datetime] = _utc_now,
        busy_timeout_seconds: float = 30.0,
    ):
        self.path = Path(path).expanduser().resolve()
        ensure_directory_nofollow(self.path.parent)
        if busy_timeout_seconds <= 0 or not math.isfinite(busy_timeout_seconds):
            raise ValueError("busy_timeout_seconds must be finite and positive")
        self._busy_timeout_ms = int(busy_timeout_seconds * 1000)
        self.default_problem_id = problem_id
        self._clock = clock
        self._thread_lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.path), timeout=self._busy_timeout_ms / 1000, isolation_level=None,
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            connection.execute("PRAGMA synchronous = FULL")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _connection(self):
        """Yield one operation-scoped connection and always close it.

        ``sqlite3.Connection`` implements transaction commit/rollback in its
        context manager, but leaving that context does not close the
        connection.  Explicit closure prevents delayed WAL checkpointing from
        changing durable database bytes after a controller operation returns.
        """
        connection = None
        try:
            connection = self._connect()
            with connection:
                yield connection
        except (sqlite3.OperationalError, OSError) as exc:
            # Import lazily: recovery signals depend on the HPO bridge, which
            # itself imports store schemas during module initialization.
            from .recovery import defer_control_store_failure
            defer_control_store_failure(exc)
            raise
        finally:
            if connection is not None:
                connection.close()

    def _initialize(self) -> None:
        with self._thread_lock, self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise StoreVersionError(
                    f"database schema {version} is newer than supported schema {SCHEMA_VERSION}"
                )
            if version == 0:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _SCHEMA_SQL
                    + f"\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;"
                )
                connection.execute(
                    "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )
            elif version != SCHEMA_VERSION:
                # There is deliberately no best-effort opening of an unknown
                # older layout.  A future migration must be explicit and tested.
                raise StoreVersionError(
                    f"database schema {version} requires an explicit migration to {SCHEMA_VERSION}"
                )

    @contextmanager
    def _transaction(self):
        with self._thread_lock, self._connection() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def _now(self) -> str:
        return _iso(self._clock())

    def _audit(
        self,
        connection: sqlite3.Connection,
        action: str,
        entity_kind: str,
        entity_id: str,
        payload: Mapping[str, Any],
    ) -> None:
        occurred_at = self._now()
        previous = connection.execute(
            "SELECT event_hash FROM audit_events ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous_hash = previous["event_hash"] if previous else "0" * 64
        normalized = json.loads(canonical_json(payload))
        event_hash = canonical_hash({
            "occurred_at": occurred_at,
            "action": action,
            "entity_kind": entity_kind,
            "entity_id": entity_id,
            "payload": normalized,
            "previous_hash": previous_hash,
        })
        connection.execute(
            """INSERT INTO audit_events(
                   occurred_at, action, entity_kind, entity_id, payload_json,
                   previous_hash, event_hash
               ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                occurred_at, action, entity_kind, entity_id,
                canonical_json(normalized), previous_hash, event_hash,
            ),
        )

    @staticmethod
    def _assert_immutable(
        connection: sqlite3.Connection,
        table: str,
        where: str,
        values: Sequence[Any],
        content_hash: str,
        identifier: str,
    ) -> bool:
        # Table and where are internal constants, never caller-provided SQL.
        row = connection.execute(
            f"SELECT content_hash FROM {table} WHERE {where}", values  # noqa: S608
        ).fetchone()
        if row is None:
            return False
        if row["content_hash"] != content_hash:
            raise ImmutableRecordError(
                f"{table} identifier {identifier!r} already has different immutable content"
            )
        return True

    def put_problem(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec | None = None,
    ) -> bool:
        """Persist a compiled contract; return ``False`` for an exact replay."""
        origin_blockers = problem.input_origin_blockers()
        if origin_blockers:
            raise TestMetricSelectionError("; ".join(origin_blockers))
        problem_payload = problem.to_dict()
        _assert_no_credentials(problem_payload, "problem contract")
        _assert_selection_payload(
            _pre_final_problem_contract_payload(problem_payload),
            "problem contract",
        )
        if adapter is not None:
            adapter_payload = adapter.to_dict()
            _assert_no_credentials(adapter_payload, "trainer adapter contract")
            _assert_selection_payload(
                _pre_final_adapter_contract_payload(adapter_payload, problem_payload),
                "trainer adapter contract",
            )
        payload_json = problem.to_json()
        fingerprint = problem.canonical_fingerprint
        trainer_fingerprint = (
            canonical_hash(problem.trainer) if problem.trainer is not None else None
        )
        model_fingerprint = adapter.model_fingerprint if adapter else None
        dataset_fingerprint = problem.dataset.fingerprint if problem.dataset else None
        evaluator_fingerprint = problem.evaluator.fingerprint if problem.evaluator else None
        source_revision = problem.repository.revision if problem.repository else None
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT problem_id FROM problems WHERE problem_id = ?", (problem.problem_id,)
            ).fetchone()
            if row is not None:
                stored = self._verified_problem(connection, problem.problem_id)
                if stored.canonical_fingerprint != fingerprint:
                    raise ImmutableRecordError(
                        f"problem {problem.problem_id!r} already has a different contract"
                    )
                return False
            connection.execute(
                """INSERT INTO problems(
                       problem_id, fingerprint, trainer_fingerprint, model_fingerprint,
                       dataset_fingerprint, evaluator_fingerprint, source_revision,
                       payload_json, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem.problem_id, fingerprint, trainer_fingerprint, model_fingerprint,
                    dataset_fingerprint, evaluator_fingerprint, source_revision,
                    payload_json, self._now(),
                ),
            )
            if problem.dataset:
                connection.executemany(
                    """INSERT INTO problem_splits(
                           problem_id, split_name, purpose, fingerprint
                       ) VALUES (?, ?, ?, ?)""",
                    [
                        (problem.problem_id, split.name, split.purpose.value, split.fingerprint)
                        for split in problem.dataset.splits
                    ],
                )
            if problem.repository:
                source_payload = {
                    "source_root": problem.repository.source_root,
                    "remote_url": problem.repository.remote_url,
                    "installed_distribution": problem.repository.installed_distribution,
                }
                self._insert_source_revision(
                    connection, problem.problem_id, "trainer", "base",
                    problem.repository.revision, source_payload,
                )
            if adapter:
                self._insert_source_revision(
                    connection, problem.problem_id, "adapter", adapter.adapter_id,
                    adapter.source_revision, adapter.to_dict(),
                )
            self._audit(
                connection, "created", "problem", problem.problem_id,
                {"fingerprint": fingerprint},
            )
        return True

    def _insert_source_revision(
        self,
        connection: sqlite3.Connection,
        problem_id: str,
        source_kind: str,
        source_id: str,
        revision: str,
        payload: Mapping[str, Any],
    ) -> None:
        payload_json, content_hash = _checked_json_payload(payload)
        connection.execute(
            """INSERT INTO source_revisions(
                   problem_id, source_kind, source_id, revision, content_hash, payload_json
               ) VALUES (?, ?, ?, ?, ?, ?)""",
            (problem_id, source_kind, source_id, revision, content_hash, payload_json),
        )

    def get_problem(self, problem_id: str) -> ProblemSpec | None:
        """Return a content-authenticated persisted problem contract."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT problem_id FROM problems WHERE problem_id = ?", (problem_id,)
            ).fetchone()
            return self._verified_problem(connection, problem_id) if row else None

    def problem_fingerprints(self, problem_id: str) -> Mapping[str, str | None]:
        """Return the immutable component fingerprints for one problem."""
        with self._connection() as connection:
            self._verified_problem(connection, problem_id)
            row = connection.execute(
                """SELECT fingerprint, trainer_fingerprint, model_fingerprint,
                          dataset_fingerprint, evaluator_fingerprint, source_revision
                   FROM problems WHERE problem_id = ?""",
                (problem_id,),
            ).fetchone()
        if row is None:
            raise KeyError(problem_id)
        return dict(row)

    @classmethod
    def _verified_problem(
        cls,
        connection: sqlite3.Connection,
        problem_id: str,
    ) -> ProblemSpec:
        """Authenticate a problem payload and all security-sensitive indexes."""
        row = connection.execute(
            """SELECT problem_id, fingerprint, trainer_fingerprint,
                      dataset_fingerprint, evaluator_fingerprint, source_revision,
                      payload_json
               FROM problems WHERE problem_id = ?""",
            (problem_id,),
        ).fetchone()
        if row is None:
            raise KeyError(problem_id)
        try:
            problem = ProblemSpec.from_dict(json.loads(row["payload_json"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ImmutableRecordError(
                f"problem {problem_id!r} has an invalid authenticated payload"
            ) from exc
        if (
            problem.problem_id != row["problem_id"]
            or problem.canonical_fingerprint != row["fingerprint"]
        ):
            raise ImmutableRecordError(
                f"problem {problem_id!r} payload differs from its immutable fingerprint"
            )
        derived = {
            "trainer_fingerprint": (
                canonical_hash(problem.trainer) if problem.trainer is not None else None
            ),
            "dataset_fingerprint": (
                problem.dataset.fingerprint if problem.dataset else None
            ),
            "evaluator_fingerprint": (
                problem.evaluator.fingerprint if problem.evaluator else None
            ),
            "source_revision": (
                problem.repository.revision if problem.repository else None
            ),
        }
        changed = [name for name, value in derived.items() if row[name] != value]
        if changed:
            raise ImmutableRecordError(
                f"problem {problem_id!r} indexes differ from authenticated content: "
                + ", ".join(changed)
            )
        expected_splits = sorted(
            (
                split.name,
                split.purpose.value,
                split.fingerprint,
            )
            for split in (problem.dataset.splits if problem.dataset else ())
        )
        indexed_splits = [
            (item["split_name"], item["purpose"], item["fingerprint"])
            for item in connection.execute(
                """SELECT split_name, purpose, fingerprint FROM problem_splits
                   WHERE problem_id = ? ORDER BY split_name""",
                (problem_id,),
            ).fetchall()
        ]
        if indexed_splits != expected_splits:
            raise ImmutableRecordError(
                f"problem {problem_id!r} split indexes differ from its authenticated contract"
            )
        return problem

    def put_evidence(
        self,
        problem_id: str,
        record: EvidenceRecord,
        *,
        final_evaluation_only: bool = False,
    ) -> bool:
        """Persist evidence while enforcing the final-test firewall.

        Holdout evidence can be retained for a frozen final evaluation only
        after selection has been sealed.  Such rows are never returned from a
        selection query.
        """
        validate_evidence_provenance((record,))
        _assert_no_credentials(record.to_dict(), "evidence record")
        is_test = contains_test_information(record)
        with self._transaction() as connection:
            sealed = self._selection_sealed(connection, problem_id)
            if record.derived_from_record_ids:
                placeholders = ", ".join("?" for _ in record.derived_from_record_ids)
                parent_rows = connection.execute(
                    "SELECT record_id, selection_eligible FROM evidence "
                    f"WHERE problem_id = ? AND record_id IN ({placeholders})",  # noqa: S608
                    (problem_id, *record.derived_from_record_ids),
                ).fetchall()
                parent_safety = {
                    row["record_id"]: bool(row["selection_eligible"])
                    for row in parent_rows
                }
                unresolved = set(record.derived_from_record_ids) - set(parent_safety)
                if unresolved:
                    raise TestMetricSelectionError(
                        "derived evidence has unresolved provenance parents: "
                        + ", ".join(sorted(unresolved))
                    )
                if not all(parent_safety.values()):
                    is_test = True
            if is_test and not (final_evaluation_only and sealed):
                raise TestMetricSelectionError(
                    "test-derived evidence is unavailable until selection is sealed"
                )
            if final_evaluation_only and not is_test:
                raise TestMetricSelectionError(
                    "final_evaluation_only is reserved for explicitly holdout-derived evidence"
                )
            exists = self._assert_immutable(
                connection, "evidence", "problem_id = ? AND record_id = ?",
                (problem_id, record.record_id), record.content_hash, record.record_id,
            )
            if exists:
                return False
            if sealed and not final_evaluation_only:
                raise TestMetricSelectionError(
                    "selection is sealed; new pre-final evidence cannot be added"
                )
            connection.execute(
                """INSERT INTO evidence(
                       problem_id, record_id, kind, content_hash, payload_json,
                       selection_eligible, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id, record.record_id, record.kind.value, record.content_hash,
                    record.to_json(), int(not is_test), self._now(),
                ),
            )
            self._audit(
                connection, "recorded", "evidence", record.record_id,
                {"content_hash": record.content_hash, "selection_eligible": not is_test},
            )
        return True

    def list_evidence(
        self,
        problem_id: str,
        *,
        for_selection: bool = True,
    ) -> tuple[EvidenceRecord, ...]:
        """List provenance-checked evidence visible to the requested phase."""
        where = "problem_id = ?"
        if for_selection:
            where += " AND selection_eligible = 1"
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT payload_json FROM evidence WHERE {where} ORDER BY record_id",  # noqa: S608
                (problem_id,),
            ).fetchall()
        records = tuple(EvidenceRecord.from_dict(json.loads(row["payload_json"])) for row in rows)
        if for_selection and any(contains_test_information(record) for record in records):
            # Defense in depth against a corrupt or manually edited database.
            raise TestMetricSelectionError("selection query encountered test-derived evidence")
        return records

    def put_proposal(self, problem_id: str, proposal: ResearchProposal) -> bool:
        """Persist a new immutable hypothesis or recognize an exact replay."""
        _assert_selection_payload(proposal.to_dict(), "research proposal")
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, "proposals", "problem_id = ? AND proposal_id = ?",
                (problem_id, proposal.proposal_id), proposal.content_hash,
                proposal.proposal_id,
            )
            if exists:
                return False
            self._assert_selection_open(connection, problem_id)
            duplicate = connection.execute(
                """SELECT proposal_id FROM proposals
                   WHERE problem_id = ? AND semantic_hash = ?
                   ORDER BY proposal_id LIMIT 1""",
                (problem_id, proposal.semantic_hash),
            ).fetchone()
            # A rejected duplicate is scientific negative evidence, not
            # authority to schedule another hypothesis. Keep its actual
            # content/reason without inventing an evidence-driven difference.
            if (duplicate and proposal.status != ProposalStatus.REJECTED
                    and not (proposal.evidence_driven_difference or "").strip()):
                raise DuplicateHypothesisError(
                    f"proposal {proposal.proposal_id!r} repeats {duplicate['proposal_id']!r} "
                    "without an evidence-driven difference"
                )
            now = self._now()
            connection.execute(
                """INSERT INTO proposals(
                       problem_id, proposal_id, generation_number, content_hash,
                       semantic_hash, status, rejection_reason, payload_json,
                       created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id, proposal.proposal_id, proposal.generation_number,
                    proposal.content_hash, proposal.semantic_hash, proposal.status.value,
                    proposal.rejection_reason, proposal.to_json(), now, now,
                ),
            )
            self._audit(
                connection, "created", "proposal", proposal.proposal_id,
                {"content_hash": proposal.content_hash, "semantic_hash": proposal.semantic_hash},
            )
        return True

    def update_proposal_status(
        self,
        problem_id: str,
        proposal_id: str,
        status: ProposalStatus,
        *,
        rejection_reason: str | None = None,
    ) -> None:
        """Record a proposal transition and its exact rejection reason."""
        if status in {
            ProposalStatus.REJECTED,
            ProposalStatus.GATE_FAILED,
            ProposalStatus.EXPERIMENT_FAILED,
        }:
            if not rejection_reason or not rejection_reason.strip():
                raise ValueError(
                    "a rejected, gate-failed, or experiment-failed proposal "
                    "requires an exact reason"
                )
        elif rejection_reason is not None:
            raise ValueError(
                "rejection_reason is only valid for rejected or failed proposals"
            )
        if rejection_reason is not None:
            rejection_reason = sanitize_persisted_diagnostic(rejection_reason)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status, rejection_reason FROM proposals WHERE problem_id = ? AND proposal_id = ?",
                (problem_id, proposal_id),
            ).fetchone()
            if row is None:
                raise KeyError(proposal_id)
            if row["status"] == status.value and row["rejection_reason"] == rejection_reason:
                return
            self._assert_selection_open(connection, problem_id)
            updated_at = self._now()
            connection.execute(
                """UPDATE proposals SET status = ?, rejection_reason = ?, updated_at = ?
                   WHERE problem_id = ? AND proposal_id = ?""",
                (status.value, rejection_reason, updated_at, problem_id, proposal_id),
            )
            self._audit(
                connection, "status_changed", "proposal", proposal_id,
                {"from": row["status"], "to": status.value, "reason": rejection_reason,
                 "problem_id": problem_id, "updated_at": updated_at},
            )

    def list_proposals(
        self,
        problem_id: str,
        *,
        generation_number: int | None = None,
    ) -> tuple[ResearchProposal, ...]:
        """List typed proposals in deterministic generation and ID order."""
        sql = "SELECT payload_json, status, rejection_reason FROM proposals WHERE problem_id = ?"
        values: list[Any] = [problem_id]
        if generation_number is not None:
            sql += " AND generation_number = ?"
            values.append(generation_number)
        sql += " ORDER BY generation_number, proposal_id"
        with self._connection() as connection:
            rows = connection.execute(sql, values).fetchall()
        result = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            payload["status"] = row["status"]
            payload["rejection_reason"] = row["rejection_reason"]
            result.append(ResearchProposal.from_dict(payload))
        return tuple(result)

    def put_recipe(
        self,
        problem_id: str,
        recipe: RecipeBundle,
        *,
        proposal_id: str | None = None,
    ) -> bool:
        """Persist a compiled immutable recipe and optional proposal lineage."""
        recipe_payload = recipe.to_dict()
        _assert_no_credentials(recipe_payload, "recipe bundle")
        _assert_selection_payload(
            _pre_final_recipe_contract_payload(recipe_payload),
            "recipe bundle",
        )
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, "recipes", "problem_id = ? AND recipe_id = ?",
                (problem_id, recipe.recipe_id), recipe.content_hash, recipe.recipe_id,
            )
            if exists:
                return False
            self._assert_selection_open(connection, problem_id)
            connection.execute(
                """INSERT INTO recipes(
                       problem_id, recipe_id, proposal_id, content_hash,
                       source_patch_plugin_hash, dependency_identity,
                       parent_recipe_ids_json, payload_json, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id, recipe.recipe_id, proposal_id, recipe.content_hash,
                    recipe.source_patch_plugin_hash, recipe.dependency_identity,
                    canonical_json(recipe.parent_recipe_ids), recipe.to_json(), self._now(),
                ),
            )
            self._audit(
                connection, "created", "recipe", recipe.recipe_id,
                {
                    "content_hash": recipe.content_hash,
                    "patch_plugin_hash": recipe.source_patch_plugin_hash,
                    "parents": recipe.parent_recipe_ids,
                },
            )
        return True

    def get_recipe(self, problem_id: str, recipe_id: str) -> RecipeBundle | None:
        """Return one immutable recipe bundle when present."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT content_hash, payload_json FROM recipes
                   WHERE problem_id = ? AND recipe_id = ?""",
                (problem_id, recipe_id),
            ).fetchone()
        if row is None:
            return None
        recipe = RecipeBundle.from_dict(json.loads(row["payload_json"]))
        if recipe.content_hash != row["content_hash"]:
            raise ImmutableRecordError(
                f"recipe {recipe_id!r} payload disagrees with its durable content hash"
            )
        return recipe

    def get_recipe_proposal(
        self, problem_id: str, recipe_id: str
    ) -> ResearchProposal | None:
        """Return the typed proposal linked to a compiled recipe, when present."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT p.content_hash, p.payload_json, p.status, p.rejection_reason
                   FROM recipes r LEFT JOIN proposals p
                     ON p.problem_id = r.problem_id AND p.proposal_id = r.proposal_id
                   WHERE r.problem_id = ? AND r.recipe_id = ?""",
                (problem_id, recipe_id),
            ).fetchone()
        if row is None or row["payload_json"] is None:
            return None
        payload = json.loads(row["payload_json"])
        payload["status"] = row["status"]
        payload["rejection_reason"] = row["rejection_reason"]
        proposal = ResearchProposal.from_dict(payload)
        if proposal.content_hash != row["content_hash"]:
            raise ImmutableRecordError(
                f"proposal linked to recipe {recipe_id!r} disagrees with durable state"
            )
        return proposal

    def list_recipes(self, problem_id: str) -> tuple[RecipeBundle, ...]:
        """List immutable recipe bundles in stable recipe-ID order."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT recipe_id, content_hash, payload_json FROM recipes
                   WHERE problem_id = ? ORDER BY recipe_id""",
                (problem_id,),
            ).fetchall()
        recipes = []
        for row in rows:
            recipe = RecipeBundle.from_dict(json.loads(row["payload_json"]))
            if recipe.content_hash != row["content_hash"]:
                raise ImmutableRecordError(
                    f"recipe {row['recipe_id']!r} payload disagrees with durable state"
                )
            recipes.append(recipe)
        return tuple(recipes)

    def record_compatibility(
        self,
        problem_id: str,
        left_recipe_id: str,
        right_recipe_id: str,
        *,
        compatible: bool,
        findings: Sequence[str],
        details: Mapping[str, Any] | None = None,
    ) -> bool:
        """Persist one deterministic pairwise compatibility finding."""
        left, right = sorted((left_recipe_id, right_recipe_id))
        if left == right:
            raise ValueError("a recipe cannot have a compatibility edge to itself")
        payload = {
            "left_recipe_id": left,
            "right_recipe_id": right,
            "compatible": compatible,
            "findings": tuple(findings),
            "details": details or {},
        }
        _assert_selection_payload(payload, "compatibility finding")
        payload_json, content_hash = _checked_json_payload(payload)
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, "compatibility_edges",
                "problem_id = ? AND left_recipe_id = ? AND right_recipe_id = ?",
                (problem_id, left, right), content_hash, f"{left}:{right}",
            )
            if exists:
                return False
            self._assert_selection_open(connection, problem_id)
            connection.execute(
                """INSERT INTO compatibility_edges(
                       problem_id, left_recipe_id, right_recipe_id, compatible,
                       content_hash, payload_json, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (problem_id, left, right, int(compatible), content_hash, payload_json, self._now()),
            )
            self._audit(
                connection, "recorded", "compatibility", f"{left}:{right}",
                {"content_hash": content_hash, "compatible": compatible},
            )
        return True

    def record_gate_result(
        self,
        problem_id: str,
        recipe_id: str,
        gate_name: str,
        *,
        attempt: int,
        passed: bool,
        exact_failure: str | None = None,
        consumed_resources: Mapping[str, float] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> bool:
        """Persist one gate attempt including failure and resource evidence."""
        if attempt <= 0:
            raise ValueError("gate attempt must be positive")
        if passed == bool(exact_failure):
            raise ValueError("exact_failure must be present exactly when a gate fails")
        if exact_failure is not None:
            exact_failure = sanitize_persisted_diagnostic(exact_failure)
        sanitized_details = sanitize_persisted_diagnostic_payload(details or {})
        payload = {
            "recipe_id": recipe_id,
            "gate_name": gate_name,
            "attempt": attempt,
            "passed": passed,
            "exact_failure": exact_failure,
            "consumed_resources": consumed_resources or {},
            "details": sanitized_details,
        }
        _assert_selection_payload(payload, "gate result")
        payload_json, content_hash = _checked_json_payload(payload)
        identifier = f"{recipe_id}:{gate_name}:{attempt}"
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, "gate_results",
                "problem_id = ? AND recipe_id = ? AND gate_name = ? AND attempt = ?",
                (problem_id, recipe_id, gate_name, attempt), content_hash, identifier,
            )
            if exists:
                return False
            self._assert_selection_open(connection, problem_id)
            connection.execute(
                """INSERT INTO gate_results(
                       problem_id, recipe_id, gate_name, attempt, passed,
                       content_hash, payload_json, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id, recipe_id, gate_name, attempt, int(passed),
                    content_hash, payload_json, self._now(),
                ),
            )
            self._audit(
                connection, "recorded", "gate_result", identifier,
                {"content_hash": content_hash, "passed": passed, "failure": exact_failure},
            )
        return True

    def record_experiment(
        self,
        problem_id: str,
        result: ExperimentResult,
        *,
        phase: str,
    ) -> bool:
        """Persist one immutable result, rejecting holdout use before final evaluation."""
        if not phase or not phase.strip():
            raise ValueError("experiment phase must be explicit")
        _assert_no_credentials(result.to_dict(), "experiment result")
        with self._transaction() as connection:
            purpose = self._split_purpose(connection, problem_id, result.split_name)
            generated_confirmation_fold = self._generated_confirmation_fold_allowed(
                connection, problem_id, result, phase
            )
            if result.split_purpose != purpose and not generated_confirmation_fold:
                raise TestMetricSelectionError(
                    f"result labels split {result.split_name!r} as "
                    f"{result.split_purpose.value!r}, but the immutable contract says "
                    f"{purpose.value!r}"
                )
            is_test = purpose.is_test
            sealed = self._selection_sealed(connection, problem_id)
            if is_test and (phase != "final_evaluation" or not sealed):
                raise TestMetricSelectionError(
                    f"split {result.split_name!r} is frozen until final evaluation after selection"
                )
            if phase == "final_evaluation" and not is_test:
                raise TestMetricSelectionError(
                    "final_evaluation phase must use an explicitly test-labelled split"
                )
            if not is_test:
                _assert_selection_payload(result.to_dict(), "pre-final experiment result")
            record = {
                "phase": phase,
                "selection_eligible": not is_test,
                "result": result.to_dict(),
            }
            payload_json, content_hash = _checked_json_payload(record)
            exists = self._assert_immutable(
                connection, "experiments", "problem_id = ? AND experiment_id = ?",
                (problem_id, result.experiment_id), content_hash, result.experiment_id,
            )
            if exists:
                return False
            if not is_test:
                self._assert_selection_open(connection, problem_id)
            if is_test:
                problem = self._verified_problem(connection, problem_id)
                policy = problem.final_test_policy
                if policy is None or policy.disabled or result.split_name not in policy.split_names:
                    raise TestMetricSelectionError(
                        f"split {result.split_name!r} is not approved by the final-test policy"
                    )
                completed_final_evaluations = sum(
                    stored_phase == "final_evaluation"
                    for _, stored_phase, _ in self._verified_experiment_rows(
                        connection, problem_id
                    )
                )
                if completed_final_evaluations >= policy.max_evaluations:
                    raise TestMetricSelectionError(
                        "final-test evaluation count would exceed the immutable policy cap"
                    )
            connection.execute(
                """INSERT INTO experiments(
                       problem_id, experiment_id, recipe_id, phase, split_name,
                       content_hash, payload_json, selection_eligible, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id, result.experiment_id, result.recipe_id, phase,
                    result.split_name, content_hash, payload_json, int(not is_test), self._now(),
                ),
            )
            self._audit(
                connection, "recorded", "experiment", result.experiment_id,
                {
                    "content_hash": content_hash, "phase": phase,
                    "split_name": result.split_name, "selection_eligible": not is_test,
                },
            )
        return True

    def record_quarantined_observation(
        self,
        problem_id: str,
        observation_id: str,
        *,
        phase: str,
        payload: Mapping[str, Any],
        contains_final_test: bool = False,
    ) -> bool:
        """Retain completed work before settlement without making it selectable.

        Final-test observations live only in this quarantine after the
        selection seal.  Ordinary callers cannot retrieve them through any
        pre-final experiment, evidence, proposal, or artifact query.
        """
        if not observation_id.strip() or not phase.strip():
            raise ValueError("quarantined observation identity and phase are required")
        if contains_final_test:
            if phase != "final_evaluation":
                raise TestMetricSelectionError(
                    "final-test observations require the final_evaluation phase"
                )
            sanitized_payload = sanitize_persisted_diagnostic_payload(
                payload, redact_test_measurements=False
            )
            _assert_no_credentials(
                sanitized_payload, "final-test quarantined observation"
            )
        else:
            sanitized_payload = sanitize_persisted_diagnostic_payload(payload)
            _assert_selection_payload(
                sanitized_payload, "quarantined observation"
            )
        record = {
            "observation_id": observation_id,
            "phase": phase,
            "contains_final_test": contains_final_test,
            "payload": dict(sanitized_payload),
        }
        payload_json, content_hash = _checked_json_payload(record)
        with self._transaction() as connection:
            if contains_final_test and not self._selection_sealed(
                connection, problem_id
            ):
                raise TestMetricSelectionError(
                    "final-test observation requires a frozen selection seal"
                )
            exists = self._assert_immutable(
                connection,
                "quarantined_observations",
                "problem_id = ? AND observation_id = ?",
                (problem_id, observation_id),
                content_hash,
                observation_id,
            )
            if exists:
                return False
            connection.execute(
                """INSERT INTO quarantined_observations(
                       problem_id, observation_id, phase, contains_final_test,
                       content_hash, payload_json, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id,
                    observation_id,
                    phase,
                    int(contains_final_test),
                    content_hash,
                    payload_json,
                    self._now(),
                ),
            )
            self._audit(
                connection,
                "recorded",
                "quarantined_observation",
                observation_id,
                {
                    "content_hash": content_hash,
                    "phase": phase,
                    "contains_final_test": contains_final_test,
                },
            )
        return True

    def get_quarantined_observation(
        self,
        problem_id: str,
        observation_id: str,
        *,
        include_final_test: bool = False,
    ) -> Mapping[str, Any] | None:
        """Read a quarantined observation under an explicit holdout boundary."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT observation_id, phase, contains_final_test,
                          content_hash, payload_json
                   FROM quarantined_observations
                   WHERE problem_id = ? AND observation_id = ?""",
                (problem_id, observation_id),
            ).fetchone()
            if row is None:
                return None
            record = self._verified_quarantined_row(row)
            if record["contains_final_test"]:
                if not include_final_test:
                    raise TestMetricSelectionError(
                        "final-test observation is unavailable to pre-final callers"
                    )
                if not self._selection_sealed(connection, problem_id):
                    raise TestMetricSelectionError(
                        "final-test observation has no frozen selection seal"
                    )
        return record

    def list_quarantined_observations(
        self,
        problem_id: str,
        *,
        phase: str,
        include_final_test: bool = False,
    ) -> tuple[Mapping[str, Any], ...]:
        """List atomic pre-settlement commits under an explicit holdout gate."""
        if not phase.strip():
            raise ValueError("quarantined observation phase is required")
        with self._connection() as connection:
            if include_final_test and not self._selection_sealed(
                connection, problem_id
            ):
                raise TestMetricSelectionError(
                    "final-test observations require a frozen selection seal"
                )
            rows = connection.execute(
                """SELECT observation_id, phase, contains_final_test,
                          content_hash, payload_json
                   FROM quarantined_observations
                   WHERE problem_id = ? ORDER BY observation_id""",
                (problem_id,),
            ).fetchall()
            records = tuple(self._verified_quarantined_row(row) for row in rows)
        return tuple(
            record for record in records
            if record["phase"] == phase
            and (
                not record["contains_final_test"] or include_final_test
            )
        )

    def _verified_quarantined_row(
        self, row: sqlite3.Row
    ) -> Mapping[str, Any]:
        """Authenticate quarantine content and its mutable SQL indexes."""
        record = self._verified_mapping(row, "quarantined observation")
        if set(record) != {
            "observation_id", "phase", "contains_final_test", "payload",
        }:
            raise ImmutableRecordError(
                "quarantined observation has an invalid authenticated envelope"
            )
        observation_id_valid = (
            isinstance(record["observation_id"], str)
            and bool(record["observation_id"].strip())
        )
        phase_valid = (
            isinstance(record["phase"], str)
            and bool(record["phase"].strip())
        )
        if not all((
            observation_id_valid,
            phase_valid,
            type(record["contains_final_test"]) is bool,
            isinstance(record["payload"], Mapping),
        )):
            raise ImmutableRecordError(
                "quarantined observation has invalid authenticated fields"
            )
        indexed = {
            "observation_id": row["observation_id"],
            "phase": row["phase"],
            "contains_final_test": bool(row["contains_final_test"]),
        }
        authenticated = {
            name: record[name]
            for name in ("observation_id", "phase", "contains_final_test")
        }
        if indexed != authenticated:
            raise ImmutableRecordError(
                "quarantined observation indexes differ from authenticated content"
            )
        return record

    # Compatibility alias used by controllers that emphasize finality.
    put_experiment_result = record_experiment

    def list_experiments(
        self,
        problem_id: str,
        *,
        recipe_id: str | None = None,
        phase: str | None = None,
        for_selection: bool = True,
        include_superseded: bool = False,
    ) -> tuple[ExperimentResult, ...]:
        """List authenticated experiments visible to the requested phase.

        A failed confirmation reopened by authenticated operator authority is
        retained, but hidden unless explicitly requested, so it is never
        aggregated with the continuation that replaces it.
        """
        with self._connection() as connection:
            decoded = self._verified_experiment_rows(connection, problem_id)
            from .confirmation_retry import superseded_experiment_ids
            superseded = (frozenset() if include_superseded
                          else superseded_experiment_ids(self, problem_id, connection))
        selected = []
        for result, stored_phase, selection_eligible in decoded:
            if result.experiment_id in superseded:
                continue
            if recipe_id is not None and result.recipe_id != recipe_id:
                continue
            if phase is not None and stored_phase != phase:
                continue
            if for_selection and (
                not selection_eligible or result.split_purpose.is_test
            ):
                continue
            selected.append(result)
        return tuple(selected)

    def _verified_experiment_rows(
        self,
        connection: sqlite3.Connection,
        problem_id: str,
    ) -> tuple[tuple[ExperimentResult, str, bool], ...]:
        """Authenticate payloads and every denormalized experiment index."""
        rows = connection.execute(
            """SELECT experiment_id, recipe_id, phase, split_name,
                      selection_eligible, content_hash, payload_json
               FROM experiments WHERE problem_id = ? ORDER BY experiment_id""",
            (problem_id,),
        ).fetchall()
        decoded: list[tuple[ExperimentResult, str, bool]] = []
        for row in rows:
            record = self._verified_mapping(row, "experiment result")
            if set(record) != {"phase", "selection_eligible", "result"}:
                raise ImmutableRecordError(
                    "experiment record has an invalid authenticated envelope"
                )
            stored_phase = record["phase"]
            selection_eligible = record["selection_eligible"]
            if not isinstance(stored_phase, str) or not stored_phase.strip():
                raise ImmutableRecordError("experiment phase is not authenticated text")
            if type(selection_eligible) is not bool:
                raise ImmutableRecordError(
                    "experiment selection eligibility is not authenticated boolean"
                )
            result = ExperimentResult.from_dict(record["result"])
            generated_confirmation_fold = self._generated_confirmation_fold_allowed(
                connection, problem_id, result, stored_phase
            )
            purpose = self._split_purpose(
                connection, problem_id, result.split_name
            )
            if result.split_purpose != purpose and not generated_confirmation_fold:
                raise ImmutableRecordError(
                    "experiment split purpose differs from the immutable contract"
                )
            expected_selection = not result.split_purpose.is_test
            if selection_eligible != expected_selection:
                raise ImmutableRecordError(
                    "experiment selection eligibility differs from its typed split"
                )
            indexed = {
                "experiment_id": row["experiment_id"],
                "recipe_id": row["recipe_id"],
                "phase": row["phase"],
                "split_name": row["split_name"],
                "selection_eligible": bool(row["selection_eligible"]),
            }
            authenticated = {
                "experiment_id": result.experiment_id,
                "recipe_id": result.recipe_id,
                "phase": stored_phase,
                "split_name": result.split_name,
                "selection_eligible": selection_eligible,
            }
            if indexed != authenticated:
                raise ImmutableRecordError(
                    "experiment denormalized indexes differ from authenticated content"
                )
            decoded.append((result, stored_phase, selection_eligible))
        return tuple(decoded)

    @classmethod
    def _generated_confirmation_fold_allowed(
        cls,
        connection: sqlite3.Connection,
        problem_id: str,
        result: ExperimentResult,
        phase: str,
    ) -> bool:
        """Recognize a deterministic fold derived from an exploration split.

        The source split remains immutable in ``problem_splits``.  The result's
        explicit confirmation purpose and fold index distinguish the derived
        view without fabricating a new dataset identity.
        """
        if (
            phase != "confirmation"
            or result.split_purpose != SplitPurpose.CONFIRMATION_VALIDATION
            or result.fold is None
        ):
            return False
        try:
            problem = cls._verified_problem(connection, problem_id)
        except KeyError:
            return False
        policy = problem.validation_policy
        return bool(
            policy
            and policy.generate_confirmation_folds
            and result.split_name in policy.exploration_split_names
            and 0 <= result.fold < policy.folds
        )

    def record_promotion(
        self,
        problem_id: str,
        promotion_id: str,
        generation_number: int,
        decision: Mapping[str, Any],
    ) -> bool:
        """Persist an immutable deterministic portfolio-promotion decision."""
        if generation_number < 0:
            raise ValueError("generation_number must be non-negative")
        _assert_selection_payload(decision, "promotion decision")
        return self._put_named_payload(
            problem_id, "promotions", "promotion_id", promotion_id,
            decision, extra_columns={"generation_number": generation_number},
            requires_open_selection=True,
        )

    def record_generation(
        self,
        problem_id: str,
        packet: ResearchEvidencePacket,
    ) -> bool:
        """Persist one generation's complete research evidence packet."""
        _assert_selection_payload(packet.to_dict(), "research evidence packet")
        return self._put_named_payload(
            problem_id, "generation_summaries", "generation_number",
            packet.generation_number, packet, requires_open_selection=True,
        )

    def record_final_confirmation(
        self,
        problem_id: str,
        confirmation_id: str,
        recipe_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Persist validation-only finalist confirmation evidence."""
        _assert_selection_payload(payload, "confirmation result")
        return self._put_named_payload(
            problem_id, "final_confirmations", "confirmation_id", confirmation_id,
            payload, extra_columns={"recipe_id": recipe_id},
            requires_open_selection=True,
        )

    def put_artifact(
        self,
        problem_id: str,
        artifact_kind: str,
        artifact_id: str,
        payload: Mapping[str, Any],
        *,
        selection_eligible: bool = True,
    ) -> bool:
        """Persist an immutable extension artifact (curves, HPO state, reports).

        Core entities have dedicated tables.  This extension table keeps new
        provider/controller state durable without a schema migration for every
        new report kind.  Test-bearing payloads must use the typed experiment or
        evidence APIs; callers cannot mark arbitrary holdout artifacts safe.
        """
        if not selection_eligible:
            raise TestMetricSelectionError(
                "non-selection artifacts must use the sealed final-evaluation APIs"
            )
        return self._put_pre_final_artifact(
            problem_id, artifact_kind, artifact_id, payload, selection_eligible=True,
        )

    def put_structural_research_response(
        self, problem_id: str, attempt_id: str, payload: Mapping[str, Any],
    ) -> bool:
        """Retain a safe typed response without publishing selection authority.

        Unlike final-test quarantine this archive still rejects all holdout and
        credential material and cannot be extended after selection is sealed.
        Only its authenticated attempt identity is accepted; validated response
        publication remains a separate research-cache operation.
        """
        if re.fullmatch(r"[0-9a-f]{64}", attempt_id) is None or payload.get("attempt_id") != attempt_id:
            raise StoreError("structural response archive requires its exact attempt identity")
        return self._put_pre_final_artifact(
            problem_id, "research_call_structural_response", attempt_id,
            payload, selection_eligible=False,
        )

    def _put_pre_final_artifact(
        self, problem_id: str, artifact_kind: str, artifact_id: str,
        payload: Mapping[str, Any], *, selection_eligible: bool,
    ) -> bool:
        """Store guarded immutable pre-final evidence with explicit eligibility."""
        _assert_selection_payload(payload, f"{artifact_kind} artifact")
        payload_json, content_hash = _checked_json_payload(payload)
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, "artifacts",
                "problem_id = ? AND artifact_kind = ? AND artifact_id = ?",
                (problem_id, artifact_kind, artifact_id), content_hash, artifact_id,
            )
            if exists:
                return False
            # Extension artifacts are part of the selectable scientific
            # record.  Final-evaluation and narrowly scoped operational state
            # have dedicated APIs; a generic caller must never reopen the
            # hypothesis/selection ledger after the manifest is frozen.  An
            # authenticated exact replay remains a no-op above so a crash
            # between persistence and stage completion cannot brick resume.
            self._assert_selection_open(connection, problem_id)
            connection.execute(
                """INSERT INTO artifacts(
                       problem_id, artifact_kind, artifact_id, content_hash,
                       payload_json, selection_eligible, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (problem_id, artifact_kind, artifact_id, content_hash, payload_json,
                 int(selection_eligible), self._now()),
            )
            self._audit(
                connection, "recorded", artifact_kind, artifact_id,
                {"content_hash": content_hash},
            )
        return True

    def _termination_identity(self, connection, problem_id: str) -> str:
        """The current workflow's terminal identity (mirrors the controller).

        An evaluation-only execution successor has its own terminal artifact
        so it never overwrites its predecessor's report; every other workflow
        terminates under ``final``.
        """
        from .execution_revision_store import load as load_execution_revision
        from .execution_revision import ExecutionRevisionPolicy
        revision = load_execution_revision(self, problem_id, connection=connection)
        if revision is not None:
            policy = ExecutionRevisionPolicy.from_dict(revision["policy"])
            if policy.repair is not None and policy.repair.evaluation_only:
                return _REVISION_TERMINATION_PREFIX + revision["revision"]
        return "final"

    def put_operational_artifact(
        self,
        problem_id: str,
        artifact_kind: str,
        artifact_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Persist a narrow non-selection operational record, even post-seal.

        This is deliberately not a general ``selection_eligible=False`` escape
        hatch.  Only controller termination and budget/accounting records are
        accepted, with identities bound to their payload where applicable.
        Scientific results and final-test observations must use their typed
        store APIs.
        """
        if artifact_kind not in _OPERATIONAL_ARTIFACT_KINDS:
            raise StoreError(
                f"artifact kind {artifact_kind!r} is not an operational record"
            )
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("operational artifact_id must be non-empty")
        if artifact_kind == "budget_exhaustion":
            if artifact_id != "final":
                raise StoreError(
                    f"{artifact_kind} operational artifact must use id 'final'"
                )
        elif artifact_kind == "termination":
            # Bound to the current workflow identity inside the write
            # transaction below: 'final', or the current evaluation-only
            # execution successor's own terminal identity.
            if artifact_id != "final" and not artifact_id.startswith(
                _REVISION_TERMINATION_PREFIX
            ):
                raise StoreError(
                    "termination operational artifact must use id 'final' or "
                    "its evaluation-only execution revision identity"
                )
        elif artifact_kind == "operator_evaluation_config_repair":
            from .evaluation_config_repair import EvaluationConfigRepairPolicy
            if set(payload) != {"policy"}:
                raise StoreError("evaluation repair requires an exact typed policy")
            policy = EvaluationConfigRepairPolicy.from_dict(payload["policy"])
            if canonical_hash(policy) != artifact_id:
                raise StoreError("evaluation repair identity differs from its immutable policy")
        else:
            allocation_id = payload.get("allocation_id")
            if allocation_id != artifact_id:
                raise StoreError(
                    f"{artifact_kind} artifact identity must match allocation_id"
                )
        _assert_selection_payload(payload, f"{artifact_kind} operational artifact")
        payload_json, content_hash = _checked_json_payload(payload)
        with self._transaction() as connection:
            self._verified_problem(connection, problem_id)
            if artifact_kind == "termination":
                expected = self._termination_identity(connection, problem_id)
                if artifact_id != expected:
                    raise StoreError(
                        f"termination identity {artifact_id!r} differs from the "
                        f"current workflow identity {expected!r}"
                    )
            exists = self._assert_immutable(
                connection, "artifacts",
                "problem_id = ? AND artifact_kind = ? AND artifact_id = ?",
                (problem_id, artifact_kind, artifact_id), content_hash, artifact_id,
            )
            if exists:
                return False
            connection.execute(
                """INSERT INTO artifacts(
                       problem_id, artifact_kind, artifact_id, content_hash,
                       payload_json, selection_eligible, created_at
                   ) VALUES (?, ?, ?, ?, ?, 0, ?)""",
                (
                    problem_id, artifact_kind, artifact_id, content_hash,
                    payload_json, self._now(),
                ),
            )
            self._audit(
                connection, "recorded_operational", artifact_kind, artifact_id,
                {"content_hash": content_hash},
            )
        return True

    def get_artifact(
        self, problem_id: str, artifact_kind: str, artifact_id: str
    ) -> Mapping[str, Any] | None:
        """Return one immutable extension artifact without weakening its firewall."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT content_hash, payload_json FROM artifacts
                   WHERE problem_id = ? AND artifact_kind = ? AND artifact_id = ?""",
                (problem_id, artifact_kind, artifact_id),
            ).fetchone()
        return self._verified_mapping(row, f"{artifact_kind}/{artifact_id}") if row else None

    def list_artifacts(
        self, problem_id: str, artifact_kind: str
    ) -> tuple[Mapping[str, Any], ...]:
        """Return immutable artifacts of one kind in stable identity order."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT content_hash, payload_json FROM artifacts
                   WHERE problem_id = ? AND artifact_kind = ?
                   ORDER BY artifact_id""",
                (problem_id, artifact_kind),
            ).fetchall()
        return tuple(
            self._verified_mapping(row, f"{artifact_kind} artifact") for row in rows
        )

    def get_generation_payload(
        self, problem_id: str, generation_number: int
    ) -> Mapping[str, Any] | None:
        """Return an authenticated generation packet by generation number."""
        return self._get_named_payload(
            problem_id, "generation_summaries", "generation_number", generation_number
        )

    def get_promotion_payload(
        self, problem_id: str, promotion_id: str
    ) -> Mapping[str, Any] | None:
        """Return an authenticated portfolio-promotion payload by ID."""
        return self._get_named_payload(
            problem_id, "promotions", "promotion_id", promotion_id
        )

    def get_budget_snapshot(
        self, problem_id: str, snapshot_id: str
    ) -> Mapping[str, Any] | None:
        """Return an authenticated budget snapshot by immutable ID."""
        return self._get_named_payload(
            problem_id, "budget_snapshots", "snapshot_id", snapshot_id
        )

    def get_latest_budget_snapshot(
        self, problem_id: str
    ) -> Mapping[str, Any] | None:
        """Return the most recently committed, content-authenticated snapshot."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT content_hash, payload_json FROM budget_snapshots
                   WHERE problem_id = ?
                   ORDER BY created_at DESC, rowid DESC LIMIT 1""",
                (problem_id,),
            ).fetchone()
        return self._verified_mapping(row, "latest budget snapshot") if row else None

    def put_budget_snapshot(
        self,
        problem_id: str,
        snapshot_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Persist one immutable budget-manager snapshot."""
        _assert_selection_payload(payload, "budget snapshot")
        return self._put_named_payload(
            problem_id, "budget_snapshots", "snapshot_id", snapshot_id, payload,
        )

    def record_prompt_audit(self, record: Any, *, problem_id: str | None = None) -> None:
        """Implement ``research.PromptAuditSink`` without importing research.

        Pass ``problem_id`` to the store constructor when handing the store
        directly to ``ResearchEngine``.  The duck-typed record must expose the
        strict-schema ``request_id`` and ``to_dict`` interface.
        """
        resolved = problem_id or self.default_problem_id
        if not resolved:
            raise StoreError(
                "record_prompt_audit needs a problem_id-bound DiscoveryStore"
            )
        request_id = getattr(record, "request_id", None)
        to_dict = getattr(record, "to_dict", None)
        if not request_id or not callable(to_dict):
            raise TypeError("prompt audit record must expose request_id and to_dict()")
        self.put_artifact(resolved, "prompt_audit", request_id, to_dict())

    def record_research_generation(
        self,
        problem_id: str,
        generation: Any,
    ) -> bool:
        """Persist the typed research generation independently of its evidence packet."""
        number = getattr(generation, "generation_number", None)
        to_dict = getattr(generation, "to_dict", None)
        if not isinstance(number, int) or not callable(to_dict):
            raise TypeError("research generation must expose generation_number and to_dict()")
        return self.put_artifact(
            problem_id, "research_generation", str(number), to_dict(),
        )

    def list_hypotheses(
        self, problem_id: str, *, generation_number: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        """Read non-executable research history from immutable generation records.

        This is a projection, not a second mutable ledger. Rejected and pending
        hypotheses remain visible; neither is an executable recipe or a measured
        experiment. Legacy generations simply contribute no hypothesis records.
        """
        from tao_automl.discovery.research import ResearchGeneration

        if generation_number is not None and (
            type(generation_number) is not int or generation_number < 0
        ):
            raise ValueError("generation_number must be a nonnegative integer")
        generations = sorted(
            (ResearchGeneration.from_dict(raw) for raw in
             self.list_artifacts(problem_id, "research_generation")),
            key=lambda item: item.generation_number,
        )
        resolved = {
            identifier for generation in generations
            for identifier in generation.resolved_hypothesis_ids
        }
        return tuple(
            {
                **record.to_dict(),
                "disposition": (
                    "resolved_to_executable_proposal" if record.hypothesis.hypothesis_id in resolved
                    else record.status
                ),
            }
            for generation in generations
            if generation_number is None or generation.generation_number == generation_number
            for record in generation.hypothesis_records
        )

    def _put_named_payload(
        self,
        problem_id: str,
        table: str,
        id_column: str,
        identifier: str | int,
        payload: Any,
        *,
        extra_columns: Mapping[str, Any] | None = None,
        requires_open_selection: bool = False,
    ) -> bool:
        allowed = {
            "promotions": "promotion_id",
            "generation_summaries": "generation_number",
            "final_confirmations": "confirmation_id",
            "budget_snapshots": "snapshot_id",
        }
        if allowed.get(table) != id_column:
            raise ValueError("unsupported immutable payload table")
        payload_json, content_hash = _checked_json_payload(payload)
        with self._transaction() as connection:
            exists = self._assert_immutable(
                connection, table, f"problem_id = ? AND {id_column} = ?",
                (problem_id, identifier), content_hash, str(identifier),
            )
            if exists:
                return False
            if requires_open_selection:
                self._assert_selection_open(connection, problem_id)
            values = {id_column: identifier, **(extra_columns or {})}
            columns = ["problem_id", *values, "content_hash", "payload_json", "created_at"]
            placeholders = ", ".join("?" for _ in columns)
            sql_values = [problem_id, *values.values(), content_hash, payload_json, self._now()]
            connection.execute(
                f"INSERT INTO {table}({', '.join(columns)}) VALUES ({placeholders})",  # noqa: S608
                sql_values,
            )
            self._audit(
                connection, "recorded", table.rstrip("s"), str(identifier),
                {"content_hash": content_hash},
            )
        return True

    def _get_named_payload(
        self,
        problem_id: str,
        table: str,
        id_column: str,
        identifier: str | int,
    ) -> Mapping[str, Any] | None:
        allowed = {
            "promotions": "promotion_id",
            "generation_summaries": "generation_number",
            "budget_snapshots": "snapshot_id",
        }
        if allowed.get(table) != id_column:
            raise ValueError("unsupported immutable payload table")
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT content_hash, payload_json FROM {table} "  # noqa: S608
                f"WHERE problem_id = ? AND {id_column} = ?",  # noqa: S608
                (problem_id, identifier),
            ).fetchone()
        return self._verified_mapping(row, f"{table}/{identifier}") if row else None

    @staticmethod
    def _verified_mapping(row: sqlite3.Row, description: str) -> Mapping[str, Any]:
        """Decode one immutable row and fail closed on storage corruption."""
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise StoreError(f"{description} contains invalid JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise StoreError(f"{description} payload must be a JSON object")
        actual_hash = canonical_hash(payload)
        if actual_hash != row["content_hash"]:
            raise StoreError(
                f"{description} durable content hash mismatch: expected "
                f"{row['content_hash']}, found {actual_hash}"
            )
        return MappingProxyType(payload)

    def claim_stage(
        self,
        problem_id: str,
        stage: str,
        scope_id: str,
        owner: str,
        *,
        input_hash: str,
        lease_seconds: float = 300.0,
    ) -> StageClaim:
        """Atomically claim a stage, taking over only an expired/failed lease."""
        if not all(value and value.strip() for value in (stage, scope_id, owner, input_hash)):
            raise ValueError("stage, scope_id, owner, and input_hash must be non-empty")
        if lease_seconds <= 0 or not math.isfinite(lease_seconds):
            raise ValueError("lease_seconds must be finite and positive")
        now_value = self._clock()
        now = _iso(now_value)
        expires = _iso(now_value + dt.timedelta(seconds=lease_seconds))
        with self._transaction() as connection:
            # Lazy import avoids a module cycle: the upgrade implementation is
            # a narrowly scoped controller-owned store transaction boundary.
            from .protocol_upgrade import guard_claim  # pylint: disable=import-outside-toplevel
            guard_claim(self, connection, problem_id, stage, scope_id, input_hash)
            from .execution_revision_store import guard_claim as guard_execution_claim  # pylint: disable=import-outside-toplevel
            guard_execution_claim(self, connection, problem_id, stage, scope_id, input_hash)
            row = connection.execute(
                """SELECT * FROM stage_claims
                   WHERE problem_id = ? AND stage = ? AND scope_id = ?""",
                (problem_id, stage, scope_id),
            ).fetchone()
            if row and row["input_hash"] != input_hash:
                raise ImmutableRecordError(
                    f"stage {stage!r}/{scope_id!r} was previously claimed for different input"
                )
            if row and row["state"] == StageState.COMPLETED.value:
                return self._claim_from_row(row, ClaimDisposition.ALREADY_COMPLETED)
            if row and row["state"] == StageState.RUNNING.value:
                lease_live = row["lease_expires_at"] and _parse_time(row["lease_expires_at"]) > now_value
                if lease_live and row["owner"] != owner:
                    return self._claim_from_row(row, ClaimDisposition.BUSY)
                if lease_live and row["owner"] == owner:
                    connection.execute(
                        """UPDATE stage_claims SET lease_expires_at = ?, updated_at = ?
                           WHERE problem_id = ? AND stage = ? AND scope_id = ?""",
                        (expires, now, problem_id, stage, scope_id),
                    )
                    refreshed = dict(row)
                    refreshed["lease_expires_at"] = expires
                    return self._claim_from_mapping(refreshed, ClaimDisposition.ALREADY_OWNED)
                if not lease_live:
                    self._audit(
                        connection, "lease_expired", "stage", f"{stage}:{scope_id}",
                        {
                            "owner": row["owner"],
                            "attempt": row["attempt"],
                            "failure": "stage lease expired before completion",
                        },
                    )
            token = secrets.token_hex(16)
            attempt = (row["attempt"] if row else 0) + 1
            if row:
                connection.execute(
                    """UPDATE stage_claims
                       SET state = ?, owner = ?, claim_token = ?, attempt = ?,
                           lease_expires_at = ?, output_hash = NULL,
                           failure_reason = NULL, updated_at = ?
                       WHERE problem_id = ? AND stage = ? AND scope_id = ?""",
                    (
                        StageState.RUNNING.value, owner, token, attempt, expires, now,
                        problem_id, stage, scope_id,
                    ),
                )
            else:
                connection.execute(
                    """INSERT INTO stage_claims(
                           problem_id, stage, scope_id, state, owner, claim_token,
                           attempt, lease_expires_at, input_hash, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        problem_id, stage, scope_id, StageState.RUNNING.value,
                        owner, token, attempt, expires, input_hash, now,
                    ),
                )
            self._audit(
                connection, "claimed", "stage", f"{stage}:{scope_id}",
                {"owner": owner, "attempt": attempt, "input_hash": input_hash},
            )
            return StageClaim(
                problem_id, stage, scope_id, owner, token, attempt,
                StageState.RUNNING, ClaimDisposition.ACQUIRED, expires, None,
            )

    @staticmethod
    def _claim_from_row(row: sqlite3.Row, disposition: ClaimDisposition) -> StageClaim:
        return DiscoveryStore._claim_from_mapping(dict(row), disposition)

    @staticmethod
    def _claim_from_mapping(row: Mapping[str, Any], disposition: ClaimDisposition) -> StageClaim:
        return StageClaim(
            problem_id=row["problem_id"], stage=row["stage"], scope_id=row["scope_id"],
            owner=row["owner"] or "", token=row["claim_token"], attempt=row["attempt"],
            state=StageState(row["state"]), disposition=disposition,
            lease_expires_at=row["lease_expires_at"],
            output_hash=row["output_hash"] if "output_hash" in row else None,
        )

    def heartbeat_stage(
        self,
        claim: StageClaim,
        *,
        lease_seconds: float = 300.0,
    ) -> StageClaim:
        """Renew an owned stage lease or fail if ownership was lost."""
        if not claim.token:
            raise StageClaimError("a non-owning claim cannot be renewed")
        if lease_seconds <= 0 or not math.isfinite(lease_seconds):
            raise ValueError("lease_seconds must be finite and positive")
        expires = _iso(self._clock() + dt.timedelta(seconds=lease_seconds))
        with self._transaction() as connection:
            cursor = connection.execute(
                """UPDATE stage_claims SET lease_expires_at = ?, updated_at = ?
                   WHERE problem_id = ? AND stage = ? AND scope_id = ?
                     AND state = ? AND owner = ? AND claim_token = ?""",
                (
                    expires, self._now(), claim.problem_id, claim.stage, claim.scope_id,
                    StageState.RUNNING.value, claim.owner, claim.token,
                ),
            )
            if cursor.rowcount != 1:
                raise StageClaimError("stage lease is no longer owned by this claim")
        return StageClaim(
            claim.problem_id, claim.stage, claim.scope_id, claim.owner, claim.token,
            claim.attempt, StageState.RUNNING, ClaimDisposition.ALREADY_OWNED, expires,
            claim.output_hash,
        )

    def complete_stage(self, claim: StageClaim, *, output_hash: str) -> None:
        """Atomically complete an owned stage with its immutable output hash."""
        self._finish_stage(claim, StageState.COMPLETED, output_hash=output_hash)

    def fail_stage(self, claim: StageClaim, *, exact_failure: str) -> None:
        """Atomically fail an owned stage while retaining the exact reason."""
        if not exact_failure or not exact_failure.strip():
            raise ValueError("failed stages require an exact failure reason")
        self._finish_stage(
            claim,
            StageState.FAILED,
            failure_reason=sanitize_persisted_diagnostic(exact_failure),
        )

    def _finish_stage(
        self,
        claim: StageClaim,
        state: StageState,
        *,
        output_hash: str | None = None,
        failure_reason: str | None = None,
    ) -> None:
        if not claim.token:
            raise StageClaimError("a non-owning claim cannot finish a stage")
        if state == StageState.COMPLETED and not output_hash:
            raise ValueError("completed stages require an immutable output hash")
        with self._transaction() as connection:
            cursor = connection.execute(
                """UPDATE stage_claims
                   SET state = ?, output_hash = ?, failure_reason = ?,
                       lease_expires_at = NULL, updated_at = ?
                   WHERE problem_id = ? AND stage = ? AND scope_id = ?
                     AND state = ? AND owner = ? AND claim_token = ?""",
                (
                    state.value, output_hash, failure_reason, self._now(),
                    claim.problem_id, claim.stage, claim.scope_id,
                    StageState.RUNNING.value, claim.owner, claim.token,
                ),
            )
            if cursor.rowcount != 1:
                raise StageClaimError("stage lease is no longer owned by this claim")
            self._audit(
                connection, state.value, "stage", f"{claim.stage}:{claim.scope_id}",
                {
                    "owner": claim.owner, "attempt": claim.attempt,
                    "output_hash": output_hash, "failure_reason": failure_reason,
                },
            )

    def reconcile_expired_claims(self) -> tuple[str, ...]:
        """Mark abandoned running stages failed so restart state is explicit."""
        now = self._now()
        reconciled: list[str] = []
        with self._transaction() as connection:
            rows = connection.execute(
                """SELECT problem_id, stage, scope_id, owner, attempt
                   FROM stage_claims
                   WHERE state = ? AND lease_expires_at <= ?
                   ORDER BY problem_id, stage, scope_id""",
                (StageState.RUNNING.value, now),
            ).fetchall()
            for row in rows:
                identifier = f"{row['problem_id']}:{row['stage']}:{row['scope_id']}"
                reason = "stage lease expired before completion"
                connection.execute(
                    """UPDATE stage_claims
                       SET state = ?, failure_reason = ?, lease_expires_at = NULL,
                           updated_at = ?
                       WHERE problem_id = ? AND stage = ? AND scope_id = ?""",
                    (
                        StageState.FAILED.value, reason, now,
                        row["problem_id"], row["stage"], row["scope_id"],
                    ),
                )
                self._audit(
                    connection, "lease_expired", "stage", identifier,
                    {"owner": row["owner"], "attempt": row["attempt"], "failure": reason},
                )
                reconciled.append(identifier)
        return tuple(reconciled)

    def seal_selection(self, problem_id: str, *, manifest_hash: str) -> bool:
        """Freeze recipe/checkpoint selection before any final-test read."""
        if not manifest_hash or not manifest_hash.strip():
            raise ValueError("selection seal requires a manifest hash")
        with self._transaction() as connection:
            self._verified_problem(connection, problem_id)
            row = connection.execute(
                """SELECT selection_sealed, selection_manifest_hash FROM problems
                   WHERE problem_id = ?""",
                (problem_id,),
            ).fetchone()
            if row is None:
                raise KeyError(problem_id)
            if row["selection_sealed"]:
                if row["selection_manifest_hash"] != manifest_hash:
                    raise ImmutableRecordError("selection was already sealed with another manifest")
                return False
            connection.execute(
                """UPDATE problems SET selection_sealed = 1, selection_manifest_hash = ?
                   WHERE problem_id = ?""",
                (manifest_hash, problem_id),
            )
            self._audit(
                connection, "sealed", "selection", problem_id,
                {"manifest_hash": manifest_hash},
            )
        return True

    @staticmethod
    def _selection_sealed(connection: sqlite3.Connection, problem_id: str) -> bool:
        row = connection.execute(
            "SELECT selection_sealed FROM problems WHERE problem_id = ?", (problem_id,)
        ).fetchone()
        if row is None:
            raise KeyError(problem_id)
        return bool(row["selection_sealed"])

    @staticmethod
    def _assert_selection_open(connection: sqlite3.Connection, problem_id: str) -> None:
        if DiscoveryStore._selection_sealed(connection, problem_id):
            raise TestMetricSelectionError(
                "selection is sealed; pre-final scientific state is immutable"
            )

    @classmethod
    def _split_purpose(
        cls,
        connection: sqlite3.Connection,
        problem_id: str,
        split_name: str,
    ) -> SplitPurpose:
        problem = cls._verified_problem(connection, problem_id)
        splits = {
            split.name: split.purpose
            for split in (problem.dataset.splits if problem.dataset else ())
        }
        if split_name not in splits:
            raise TestMetricSelectionError(
                f"split {split_name!r} is not in the immutable dataset contract"
            )
        return splits[split_name]

    def audit_events(self, *, after_sequence: int = 0) -> tuple[AuditEvent, ...]:
        """Return hash-chained audit events after an optional sequence cursor."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT * FROM audit_events WHERE sequence > ? ORDER BY sequence""",
                (after_sequence,),
            ).fetchall()
        return tuple(
            AuditEvent(
                sequence=row["sequence"], occurred_at=row["occurred_at"],
                action=row["action"], entity_kind=row["entity_kind"],
                entity_id=row["entity_id"], payload=json.loads(row["payload_json"]),
                previous_hash=row["previous_hash"], event_hash=row["event_hash"],
            )
            for row in rows
        )

    def verify_audit_chain(self) -> bool:
        """Verify every audit hash and its predecessor linkage."""
        previous_hash = "0" * 64
        for event in self.audit_events():
            expected = canonical_hash({
                "occurred_at": event.occurred_at,
                "action": event.action,
                "entity_kind": event.entity_kind,
                "entity_id": event.entity_id,
                "payload": event.payload,
                "previous_hash": previous_hash,
            })
            if event.previous_hash != previous_hash or event.event_hash != expected:
                return False
            previous_hash = event.event_hash
        return True

    def status(self, problem_id: str) -> Mapping[str, Any]:
        """Return a compact restart/status view without exposing final metrics."""
        with self._connection() as connection:
            self._verified_problem(connection, problem_id)
            problem = connection.execute(
                """SELECT fingerprint, selection_sealed, selection_manifest_hash
                   FROM problems WHERE problem_id = ?""",
                (problem_id,),
            ).fetchone()
            if problem is None:
                raise KeyError(problem_id)
            counts = {}
            for table in (
                "evidence", "proposals", "recipes", "gate_results", "experiments",
                "quarantined_observations", "promotions", "generation_summaries",
                "final_confirmations", "artifacts",
            ):
                counts[table] = connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE problem_id = ?",  # noqa: S608
                    (problem_id,),
                ).fetchone()[0]
            stages = [dict(row) for row in connection.execute(
                """SELECT stage, scope_id, state, owner, attempt, lease_expires_at,
                          output_hash, failure_reason
                   FROM stage_claims WHERE problem_id = ? ORDER BY stage, scope_id""",
                (problem_id,),
            )]
            budget_breach_rows = list(
                connection.execute(
                    """SELECT content_hash, payload_json FROM artifacts
                       WHERE problem_id = ? AND artifact_kind = 'budget_overrun'
                       ORDER BY artifact_id""",
                    (problem_id,),
                )
            )
            latest_budget_row = connection.execute(
                """SELECT content_hash, payload_json FROM budget_snapshots
                   WHERE problem_id = ?
                   ORDER BY created_at DESC, rowid DESC LIMIT 1""",
                (problem_id,),
            ).fetchone()
            # A recovery successor has its own terminal artifact. Until that
            # artifact exists, the predecessor's termination is history, not
            # the current workflow's status.
            termination_identity = self._termination_identity(connection, problem_id)
            termination_row = connection.execute(
                """SELECT content_hash, payload_json FROM artifacts
                   WHERE problem_id = ? AND artifact_kind = 'termination'
                         AND artifact_id = ?""",
                (problem_id, termination_identity),
            ).fetchone()
        budget_breaches = [
            dict(self._verified_mapping(row, "budget_overrun artifact"))
            for row in budget_breach_rows
        ]
        latest_budget_snapshot = (
            dict(self._verified_mapping(latest_budget_row, "latest budget snapshot"))
            if latest_budget_row is not None
            else None
        )
        if latest_budget_snapshot is not None:
            _assert_selection_payload(latest_budget_snapshot, "status budget snapshot")
        termination_reason = None
        if termination_row is not None:
            termination = self._verified_mapping(
                termination_row, "final termination artifact"
            )
            raw_reason = termination.get("termination_reason")
            if not isinstance(raw_reason, str) or not raw_reason.strip():
                raise StoreError(
                    "final termination artifact has no valid termination_reason"
                )
            termination_reason = raw_reason
        hypotheses = self.list_hypotheses(problem_id)
        return {
            "problem_id": problem_id,
            "problem_fingerprint": problem["fingerprint"],
            "selection_sealed": bool(problem["selection_sealed"]),
            "selection_manifest_hash": problem["selection_manifest_hash"],
            "counts": counts,
            "stages": stages,
            "budget_breaches": budget_breaches,
            "latest_budget_snapshot": latest_budget_snapshot,
            "termination_reason": termination_reason,
            "research_hypotheses": {
                "records": len(hypotheses),
                "pending_resolution": sum(
                    item["disposition"] == "scientifically_supported_pending_resolution"
                    for item in hypotheses
                ),
                "note": "Non-executable scientific history; inspect-hypotheses shows exact dispositions.",
            },
        }

    def close(self) -> None:
        """Compatibility no-op: operations use short-lived connections."""


# Descriptive alias used in architecture documentation.
KnowledgeStore = DiscoveryStore


_CREDENTIAL_KEY_RE = re.compile(
    r"(?:^|_)(?:api_?key|api_secret|secret|client_secret|password|passwd|"
    r"authorization|proxy_authorization|access_token|refresh_token|auth_token|"
    r"bearer_token|id_token|private_key|signing_key|credentials?)(?:_|$)",
    re.IGNORECASE,
)
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?ix)\b(?:api[\s_-]?key|api[\s_-]?secret|secret|client[\s_-]?secret|"
    r"password|passwd|authorization|proxy[\s_-]?authorization|"
    r"access[\s_-]?token|refresh[\s_-]?token|auth[\s_-]?token|"
    r"bearer[\s_-]?token|id[\s_-]?token|private[\s_-]?key|"
    r"signing[\s_-]?key|credentials?)\b\s*[:=]\s*"
    r"(?:(?:bearer|basic|token|apikey)\s+)?"
    r"(?P<value>\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;\r\n]+)",
)
_AUTH_CREDENTIAL_RE = re.compile(
    r"(?i)\b(?:(?P<header>authorization)\s*:\s*)?(?:bearer|basic)\s+"
    r"(?P<value>[A-Za-z0-9][A-Za-z0-9._~+/=-]{3,})"
)
_SAFE_AUTH_DESCRIPTOR_RE = re.compile(
    r"(?ix)^(?:auth|authentication|authorization|challenge(?:[-_]response)?|"
    r"credentials?|flow|header|mechanism|method|mode|oauth2?|scheme|support|"
    r"tokens?|token[-_]?based|required|optional|enabled|disabled|configured|"
    r"supported)$"
)
_URL_CREDENTIAL_RE = re.compile(
    r"(?i)\b(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|ssh)://"
    r"[^\s/@:]+:(?P<value>[^\s/@]+)@"
)
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    re.IGNORECASE,
)
_KNOWN_CREDENTIAL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r")(?![A-Za-z0-9])"
)
_SAFE_CREDENTIAL_VALUE_RE = re.compile(
    r"(?ix)^(?:"
    r"|none|null|false|unset|required|optional|disabled|enabled|supported|"
    r"configured|available|present|missing|omitted|bearer|basic|oauth2?|"
    r"not[-_\s]?set|"
    r"redacted|\[redacted(?:_secret)?\]|<redacted>|\*+|"
    r"\$\{?[A-Z][A-Z0-9_]*\}?|env(?::|://)[A-Z][A-Z0-9_]*"
    r")$"
)
_EXCEPTION_CLASS_RE = re.compile(
    r"^\s*(?P<class>[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\s*:"
)
_SANITIZED_DIAGNOSTIC_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*: sensitive diagnostic quarantined; "
    r"reason=(?:credential|test_measurement)(?:,(?:credential|test_measurement))*; "
    r"detail_sha256=[0-9a-f]{64}$"
)


def _credential_key(value: Any) -> bool:
    normalized = _normalized_key(value)
    return _CREDENTIAL_KEY_RE.search(normalized) is not None


def _credential_value_shape(value: str) -> bool:
    candidate = value.strip().strip("'\"")
    if _SANITIZED_DIAGNOSTIC_RE.fullmatch(candidate):
        return False
    if _SAFE_CREDENTIAL_VALUE_RE.fullmatch(candidate.rstrip(".!?")):
        return False
    if _KNOWN_CREDENTIAL_TOKEN_RE.search(candidate):
        return True
    if len(candidate) < 6:
        return False
    # A credential-labelled opaque value is high confidence when it includes
    # token syntax or multiple character classes.  This deliberately leaves
    # benign prose such as ``authorization: required`` untouched.
    classes = sum((
        any(character.islower() for character in candidate),
        any(character.isupper() for character in candidate),
        any(character.isdigit() for character in candidate),
        any(not character.isalnum() for character in candidate),
    ))
    return classes >= 2 and (
        any(character.isdigit() for character in candidate)
        or any(not character.isalnum() for character in candidate)
        or len(candidate) >= 16
    )


def _credential_label_has_value(value: Any) -> bool:
    """Treat an explicit credential field as authoritative, not heuristic."""
    if value is None or value is False or value == "":
        return False
    if isinstance(value, str):
        candidate = value.strip().strip("'\"")
        if _SANITIZED_DIAGNOSTIC_RE.fullmatch(candidate):
            return False
        return _SAFE_CREDENTIAL_VALUE_RE.fullmatch(
            candidate.rstrip(".!?")
        ) is None
    if isinstance(value, bool):
        # ``authorization: true`` is a capability toggle, not credential data.
        return False
    if isinstance(value, (Mapping, list, tuple)):
        return bool(value)
    return True


def _text_contains_credential(value: str) -> bool:
    if _PEM_PRIVATE_KEY_RE.search(value) or _KNOWN_CREDENTIAL_TOKEN_RE.search(value):
        return True
    url_match = _URL_CREDENTIAL_RE.search(value)
    if url_match is not None and not _SAFE_CREDENTIAL_VALUE_RE.fullmatch(
        url_match.group("value")
    ):
        return True
    for match in _CREDENTIAL_ASSIGNMENT_RE.finditer(value):
        if _credential_label_has_value(match.group("value")):
            return True
    for match in _AUTH_CREDENTIAL_RE.finditer(value):
        candidate = match.group("value")
        if _SAFE_AUTH_DESCRIPTOR_RE.fullmatch(candidate.rstrip(".!?")):
            continue
        free_standing_token = (
            # The explicit Bearer/Basic scheme is itself a strong credential
            # label.  Preserve a small allowlist of ordinary prose above, but
            # do not require entropy: real provider tokens can be lowercase.
            (len(candidate) >= 6 and candidate.isalnum())
            or (
                len(candidate) >= 6
                and any(character.isdigit() for character in candidate)
            )
            or any(character in "._~+/=" for character in candidate)
        )
        if (
            match.group("header") is not None
            and _credential_value_shape(candidate)
        ) or (match.group("header") is None and free_standing_token):
            return True
    return False


def contains_high_confidence_credential(value: Any) -> bool:
    """Return whether a JSON-like value carries likely credential material.

    Detection is intentionally high precision at persistence boundaries.  A
    credential-labelled field must contain an opaque-looking value; ordinary
    documentation such as ``authorization: required`` is not rejected.
    """
    if isinstance(value, Mapping):
        for key, child in value.items():
            if _text_contains_credential(str(key)):
                return True
            if _credential_key(key):
                if _credential_label_has_value(child):
                    return True
            if contains_high_confidence_credential(child):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(contains_high_confidence_credential(item) for item in value)
    return isinstance(value, str) and _text_contains_credential(value)


def _diagnostic_digest(value: Any) -> str:
    try:
        serialized = canonical_json(value)
    except (TypeError, ValueError):
        serialized = repr(value)
    return hashlib.sha256(serialized.encode("utf-8", errors="replace")).hexdigest()


def _redacted_diagnostic(value: Any, reasons: Sequence[str]) -> str:
    exception_class = "SensitiveDiagnostic"
    if isinstance(value, str):
        match = _EXCEPTION_CLASS_RE.match(value)
        if match is not None:
            candidate = match.group("class").rsplit(".", maxsplit=1)[-1]
            if not _text_contains_credential(candidate):
                exception_class = candidate
    return (
        f"{exception_class}: sensitive diagnostic quarantined; "
        f"reason={','.join(sorted(set(reasons)))}; "
        f"detail_sha256={_diagnostic_digest(value)}"
    )


def sanitize_persisted_diagnostic(value: str) -> str:
    """Return a deterministic persistence-safe failure diagnostic.

    Non-sensitive diagnostics are preserved exactly.  Sensitive diagnostics
    retain only a safe exception class, policy reason, and content digest.
    """
    if not isinstance(value, str):
        raise TypeError("persisted diagnostic must be a string")
    reasons = []
    if contains_pre_final_test_measurement(value):
        reasons.append("test_measurement")
    if contains_high_confidence_credential(value):
        reasons.append("credential")
    return _redacted_diagnostic(value, reasons) if reasons else value


def sanitize_persisted_diagnostic_payload(
    value: Any,
    *,
    redact_test_measurements: bool = True,
) -> Any:
    """Recursively sanitize untrusted diagnostic fields before persistence."""
    return _sanitize_persisted_diagnostic_payload(
        value,
        redact_test_measurements=redact_test_measurements,
        inherited_test_scope=False,
    )


def _sanitize_persisted_diagnostic_payload(
    value: Any,
    *,
    redact_test_measurements: bool,
    inherited_test_scope: bool,
) -> Any:
    """Sanitize one value while carrying an enclosing final-test scope."""
    if isinstance(value, Mapping):
        safe: dict[str, Any] = {}
        local_test_scope = (
            inherited_test_scope
            or mapping_declares_test_scope(value)
            or mapping_has_nested_envelope_test_scope(value)
        )
        for key, child in value.items():
            key_text = str(key)
            normalized = _normalized_key(key_text)
            credential_field = _text_contains_credential(key_text) or (
                _credential_key(key_text) and _credential_label_has_value(child)
            )
            test_measurement_field = redact_test_measurements and (
                normalized in {
                    "test_metric", "test_metrics", "test_result", "test_results",
                    "test_score", "final_test_metric", "final_test_metrics",
                    "holdout_metric", "holdout_metrics", "holdout_result",
                    "holdout_results", "holdout_score",
                }
                or _test_measurement_key(normalized)
                or (
                    _test_scope_key(normalized)
                    and (
                        is_test_data_payload_key(normalized, child)
                        or _numeric_measurement_candidate(normalized, child)
                    )
                )
                or (
                    local_test_scope
                    and (
                        _measurement_key(normalized)
                        or _numeric_measurement_candidate(normalized, child)
                        or is_test_data_payload_key(normalized, child)
                        or (
                            _protocol_coordinate_key(normalized)
                            and contains_structured_result_payload(child)
                        )
                    )
                )
            )
            reasons = tuple(
                reason for reason, present in (
                    ("credential", credential_field),
                    ("test_measurement", test_measurement_field),
                ) if present
            )
            if reasons:
                # The replacement key itself must not look like a forbidden
                # test-result field.  Selection-boundary validators run over
                # sanitized diagnostics as a defense-in-depth check, and a
                # ``test_measurement_field_*`` marker would be indistinguishable
                # from an actual result namespace to those validators.
                safe_key = (
                    "sensitive_field_sha256_"
                    f"{_diagnostic_digest(key_text)[:16]}"
                )
                safe[safe_key] = _redacted_diagnostic(child, reasons)
            else:
                child_test_scope = (
                    (
                        local_test_scope
                        or normalized in _TEST_NAMESPACE_KEYS
                        or _test_scope_key(normalized)
                    )
                    and not _test_scope_metadata_key(normalized, child)
                    and not (
                        normalized in _TEST_NAMESPACE_KEYS
                        and is_unit_test_metadata_mapping(child)
                    )
                )
                safe[key_text] = _sanitize_persisted_diagnostic_payload(
                    child,
                    redact_test_measurements=redact_test_measurements,
                    inherited_test_scope=child_test_scope,
                )
        return safe
    if isinstance(value, tuple):
        return tuple(
            _sanitize_persisted_diagnostic_payload(
                item,
                redact_test_measurements=redact_test_measurements,
                inherited_test_scope=inherited_test_scope,
            )
            for item in value
        )
    if isinstance(value, list):
        return [
            _sanitize_persisted_diagnostic_payload(
                item,
                redact_test_measurements=redact_test_measurements,
                inherited_test_scope=inherited_test_scope,
            )
            for item in value
        ]
    if isinstance(value, str):
        reasons = []
        if redact_test_measurements and contains_pre_final_test_measurement(value):
            reasons.append("test_measurement")
        if contains_high_confidence_credential(value):
            reasons.append("credential")
        if (
            redact_test_measurements
            and inherited_test_scope
            and isinstance(value, (str, bool, int, float))
        ):
            reasons.append("test_measurement")
        return _redacted_diagnostic(value, reasons) if reasons else value
    if (
        redact_test_measurements
        and inherited_test_scope
        and isinstance(value, (bool, int, float))
    ):
        return _redacted_diagnostic(value, ("test_measurement",))
    return value


def sanitize_persisted_command_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Sanitize command arguments, including split secret-flag/value pairs."""
    safe: list[str] = []
    redact_next = False
    for token in argv:
        token_text = str(token)
        if redact_next:
            if _SANITIZED_DIAGNOSTIC_RE.fullmatch(token_text):
                # Rehydrating a command receipt must not hash its safe marker
                # again. Still screen the complete marker for injected data.
                safe.append(sanitize_persisted_diagnostic(token_text))
            elif _SAFE_CREDENTIAL_VALUE_RE.fullmatch(token_text.strip()):
                safe.append(token_text)
            else:
                safe.append(_redacted_diagnostic(token_text, ("credential",)))
            redact_next = False
            continue
        safe.append(sanitize_persisted_diagnostic(token_text))
        normalized_flag = token_text.lstrip("-").replace("-", "_")
        redact_next = _credential_key(normalized_flag) and "=" not in token_text
    return tuple(safe)


def _assert_no_credentials(payload: Any, context: str) -> None:
    if contains_high_confidence_credential(payload):
        raise SensitivePersistenceError(
            f"{context} contains high-confidence credential material"
        )


def _pre_final_problem_contract_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project a ProblemSpec onto fields that may carry selection evidence.

    The durable contract must retain the existence and immutable identity of a
    frozen final split.  Those typed structural fields are not observations,
    and consequently must not be mistaken for leaked test examples by the
    generic payload detector.  All untyped/free-form fields remain in this
    projection and are checked normally.
    """
    projected = json.loads(canonical_json(payload))
    # This typed operator-only graph is validated before storage. Preserve it
    # in the durable payload/fingerprint, not in the selection-evidence view.
    projected.pop("input_provenance", None)
    if isinstance(projected.get("known_baseline"), dict):
        projected["known_baseline"].pop("initializer_artifact_id", None)
    dataset = projected.get("dataset")
    if isinstance(dataset, dict):
        splits = dataset.get("splits")
        if isinstance(splits, list):
            dataset["splits"] = [
                split for split in splits
                if not (
                    isinstance(split, dict)
                    and _normalized_key(split.get("purpose", ""))
                    in _TEST_PURPOSE_VALUES
                )
            ]
    # FinalTestPolicy is itself a typed access-control declaration.  Result
    # values have no valid field in that schema and are rejected by schema
    # construction before this persistence boundary.
    projected.pop("final_test_policy", None)
    return projected


def _pre_final_adapter_contract_payload(
    payload: Mapping[str, Any],
    problem_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Exclude typed operator inventories and final-split path identities.

    Software-test filenames in authenticated feasibility/fold harnesses are not
    held-out dataset evidence. Keep the full harness in durable source identity
    and credential checks, but not in this selection-evidence projection.
    """
    projected = json.loads(canonical_json(payload))
    test_names: set[str] = set()
    dataset = problem_payload.get("dataset")
    if isinstance(dataset, Mapping):
        splits = dataset.get("splits")
        if isinstance(splits, Sequence) and not isinstance(splits, (str, bytes)):
            for split in splits:
                if not isinstance(split, Mapping):
                    continue
                if _normalized_key(split.get("purpose", "")) in _TEST_PURPOSE_VALUES:
                    test_names.add(str(split.get("name", "")))
    policy = problem_payload.get("final_test_policy")
    if isinstance(policy, Mapping):
        names = policy.get("split_names")
        if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
            test_names.update(str(name) for name in names)
    fingerprint_inputs = projected.get("dataset_fingerprint_inputs")
    projected.pop("remote_dataset_inputs", None)
    projected.pop("shared_reference_inputs", None)
    projected.pop("training_validation_inputs", None)
    projected.pop("trusted_feasibility_harness", None)
    projected.pop("trusted_fold_partitioner", None)
    if isinstance(fingerprint_inputs, dict):
        folded = {_normalized_key(name) for name in test_names if name}
        projected["dataset_fingerprint_inputs"] = {
            name: paths for name, paths in fingerprint_inputs.items()
            if _normalized_key(name) not in folded
        }
    return projected


def _pre_final_recipe_contract_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project typed RecipeBundle data contracts for selection-safe checking."""
    projected = json.loads(canonical_json(payload))
    disabled_policy = projected.get("disabled_final_test_policy")
    if disabled_policy is not None:
        # This closed access-control declaration is not an observation. Decode
        # it independently before classification, just as ProblemSpec's final
        # policy is structural metadata. Do not exempt a namespace or accept
        # extra fields, enabled policies, or scalar values here. The original
        # bundle, content hash, and credential check retain the complete policy.
        policy = FinalTestPolicy.from_dict(disabled_policy)
        if (
            policy.disabled is not True
            or canonical_json(disabled_policy) != canonical_json(policy.to_dict())
        ):
            raise TestMetricSelectionError("recipe contains an invalid disabled final policy")
        projected.pop("disabled_final_test_policy")
    dataset = projected.get("dataset_contract")
    if isinstance(dataset, dict):
        splits = dataset.get("splits")
        if isinstance(splits, list):
            dataset["splits"] = [
                split for split in splits
                if not (
                    isinstance(split, dict)
                    and _normalized_key(split.get("purpose", ""))
                    in _TEST_PURPOSE_VALUES
                )
            ]
    return projected


def _assert_selection_payload(payload: Any, context: str) -> None:
    """Reject test measurements or credentials in a durable payload."""
    if contains_pre_final_test_measurement(payload):
        raise TestMetricSelectionError(
            f"{context} contains test/final-test-derived fields"
        )
    _assert_no_credentials(payload, context)


def contains_pre_final_test_measurement(value: Any) -> bool:
    """Apply the exact persistence-boundary test-measurement predicate."""
    return _contains_test_marker(value)


_TEST_PURPOSE_KEYS = TEST_PURPOSE_KEYS
_TEST_PURPOSE_VALUES = TEST_PURPOSE_VALUES
_TEST_NAMESPACE_KEYS = TEST_NAMESPACE_KEYS
_SAFE_TEST_REDACTION_VALUES = frozenset({
    "__TAO_AUTOML_FINAL_INPUT_REDACTED__",
    "[REDACTED_FINAL]",
    "[REDACTED_FINAL_FIELD]",
    "[REDACTED_UNTIL_FINAL_SELECTION]",
})


def _contains_test_marker(value: Any, *, inherited_test_scope: bool = False) -> bool:
    # pylint: disable=too-many-boolean-expressions
    # Sanitized diagnostics contain the policy reason and a digest by design,
    # but no original value.  Treat only our complete, canonical sentinel as
    # safe; partial or attacker-shaped variants continue through normal
    # detection below.
    if isinstance(value, str) and _SANITIZED_DIAGNOSTIC_RE.fullmatch(value):
        return False
    if isinstance(value, str) and value in _SAFE_TEST_REDACTION_VALUES:
        return False
    explicit = {
        "test_metric", "test_metrics", "test_result", "test_results", "test_score",
        "final_test_metric", "final_test_metrics", "holdout_metric", "holdout_metrics",
        "holdout_result", "holdout_results", "holdout_score",
    }
    if isinstance(value, Mapping):
        local_test_scope = (
            inherited_test_scope
            or mapping_declares_test_scope(value)
            or mapping_has_nested_envelope_test_scope(value)
        )
        for key, item in value.items():
            normalized = _normalized_key(key)
            if (
                normalized in explicit
                or _test_measurement_key(normalized)
                or (
                    _test_scope_key(normalized)
                    and (
                        is_test_data_payload_key(normalized, item)
                        or _numeric_measurement_candidate(normalized, item)
                    )
                )
            ):
                return True
            if local_test_scope and (
                _measurement_key(normalized)
                or is_test_data_payload_key(normalized, item)
                or _numeric_measurement_candidate(normalized, item)
                or (
                    _protocol_coordinate_key(normalized)
                    and contains_structured_result_payload(item)
                )
            ):
                return True
            if normalized in {"exact_context_json", "response_contract"} and isinstance(item, str):
                try:
                    if _contains_test_marker(
                        json.loads(item),
                        inherited_test_scope=inherited_test_scope,
                    ):
                        return True
                    # Do not scan a valid one-line JSON document again as free
                    # text.  Clause-local matching would otherwise join a
                    # final-test policy or unit-test schema in one field with
                    # an unrelated finding label and number in another field
                    # and produce a false positive. Response-schema enum IDs
                    # are independently scoped strings, not measured results.
                    continue
                except json.JSONDecodeError:
                    # PromptAuditRecord independently validates canonical JSON.
                    # Invalid values still receive the conservative text scan.
                    pass
            if normalized == "exact_system_prompt" and isinstance(item, str):
                instructions, delimiter, contract = item.rpartition("\n\nRESPONSE CONTRACT: ")
                if delimiter and contract == value.get("response_contract"):
                    try:
                        parsed_contract = json.loads(contract)
                        if (_contains_test_marker(instructions, inherited_test_scope=inherited_test_scope)
                                or _contains_test_marker(parsed_contract, inherited_test_scope=inherited_test_scope)):
                            return True
                        # Only the exact independently retained contract suffix
                        # is structural JSON. Scan all preceding instructions
                        # normally; malformed or altered suffixes stay strict.
                        continue
                    except json.JSONDecodeError:
                        pass
            if (
                normalized == "exact_user_prompt"
                and isinstance(item, str)
                and item.startswith("DISCOVERY_CONTEXT_JSON\n")
            ):
                try:
                    prompt_context = json.loads(item.split("\n", 1)[1])
                    if _contains_test_marker(
                        prompt_context,
                        inherited_test_scope=inherited_test_scope,
                    ):
                        return True
                    # Research prompts use this exact structured envelope.  As
                    # above, inspect its fields rather than correlating tokens
                    # across the serialized JSON document.
                    continue
                except json.JSONDecodeError:
                    pass
            child_test_scope = (
                (
                    local_test_scope
                    or normalized in _TEST_NAMESPACE_KEYS
                    or _test_scope_key(normalized)
                )
                and not _test_scope_metadata_key(normalized, item)
                and not (
                    normalized in _TEST_NAMESPACE_KEYS
                    and is_unit_test_metadata_mapping(item)
                )
            )
            if _contains_test_marker(
                item,
                inherited_test_scope=child_test_scope,
            ):
                return True
    elif isinstance(value, (list, tuple)):
        return any(
            _contains_test_marker(
                item,
                inherited_test_scope=inherited_test_scope,
            )
            for item in value
        )
    elif (
        inherited_test_scope
        and isinstance(value, (str, bool, int, float))
    ):
        return True
    elif isinstance(value, str):
        return _free_text_test_measurement(value)
    return False


def _free_text_test_measurement(value: str) -> bool:
    """Detect a clause-local measured holdout value without joining diagnostics."""
    if contains_generic_scoped_measurement_text(value):
        return True
    scope = re.compile(
        r"(?<![A-Za-z0-9])(?:final[\s_-]*test|test(?:[\s_-]*split)?|"
        r"hold[\s_-]*out|held[\s_-]*out|final[\s_-]*evaluation)"
        r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    metric = re.compile(
        r"(?<![A-Za-z0-9])(?:metric|metrics|score|scores|result|results|accuracy|rmse|mae|"
        r"mse|loss|error|auc|auroc|precision|recall|f1|map|latency|"
        r"throughput|perplexity|performance|prediction|predictions|objective|"
        r"reward|fitness|quality|wer|cer|bleu|rouge|iou|dice)(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    number = re.compile(
        r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?%?(?![A-Za-z0-9_])"
    )
    measured = re.compile(
        r"\b(?:was|were|measured|observed|reported|achieved|reached|obtained|"
        r"scored)\b|[:=]|\bresult\b",
        re.IGNORECASE,
    )
    target = re.compile(
        r"\b(?:target|goal|required|requirement|minimum|maximum|threshold|must)\b",
        re.IGNORECASE,
    )
    measured_verb = re.compile(
        r"\b(?:was|were|measured|observed|reported|achieved|reached|obtained|"
        r"scored|result)\b",
        re.IGNORECASE,
    )
    for clause in re.split(r"(?:[;\n]+|(?<=[.!?])\s+)", value):
        marker = scope.search(clause)
        if marker is None:
            continue
        strong_scope = re.search(
            r"(?<![A-Za-z0-9])(?:final[\s_-]*test|test[\s_-]*split|"
            r"hold[\s_-]*out|held[\s_-]*out|final[\s_-]*evaluation)"
            r"(?![A-Za-z0-9])",
            clause,
            re.IGNORECASE,
        )
        if strong_scope is None and re.search(
            r"\b(?:unit|smoke|focused|regression)\s+tests?\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        if not (metric.search(clause) and number.search(clause)):
            continue
        if not measured.search(clause):
            adjacent = re.search(
                rf"{metric.pattern}\s*(?:of\s*)?{number.pattern}",
                clause,
                re.IGNORECASE,
            )
            if adjacent is None:
                continue
        if target.search(clause) and measured_verb.search(clause) is None:
            continue
        return True
    return False


def _normalized_key(value: Any) -> str:
    return normalize_structured_key(value)


def _measurement_key(normalized: str) -> bool:
    return is_measurement_key(normalized)


def _test_scope_key(normalized: str) -> bool:
    return is_test_scope_key(normalized)


def _numeric_measurement_candidate(normalized: str, value: Any) -> bool:
    """Recognize an arbitrary numeric metric without assuming its task name."""
    if not is_numeric_measurement_scalar(value):
        return False
    tokens = set(normalized.split("_"))
    # These identify protocol/configuration coordinates rather than observed
    # values.  Known metric terms above always win, e.g. ``latency_seconds``.
    return (
        not is_protocol_coordinate_key(normalized)
        and not tokens & {"evaluation", "evaluations"}
    )


def _protocol_coordinate_key(normalized: str) -> bool:
    """Return whether a key identifies an experimental coordinate, not a result."""
    return is_protocol_coordinate_key(normalized)


def _test_scope_metadata_key(normalized: str, value: Any = None) -> bool:
    """Allow only explicit protocol metadata inside a final-test namespace."""
    return is_test_scope_metadata_key(normalized, value)


def _test_measurement_key(normalized: str) -> bool:
    return _measurement_key(normalized) and _test_scope_key(normalized)


__all__ = [
    "AuditEvent", "ClaimDisposition", "contains_high_confidence_credential",
    "contains_pre_final_test_measurement",
    "DiscoveryStore", "DuplicateHypothesisError",
    "ImmutableRecordError", "KnowledgeStore", "SCHEMA_VERSION", "StageClaim",
    "StageClaimError", "StageState", "StoreError", "StoreVersionError",
    "SensitivePersistenceError", "TestMetricSelectionError",
    "sanitize_persisted_command_argv", "sanitize_persisted_diagnostic",
    "sanitize_persisted_diagnostic_payload",
]
