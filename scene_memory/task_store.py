"""Local SQLite latest TaskRun store with explicit optimistic revision checks.

No execution, automatic retry, feedback authentication or distributed-storage claim.
Only a newly created file is initialized. Existing files must match this schema.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import sqlite3

from scene_memory.task_lifecycle import TaskRun, _checked
from scene_memory.planner_bridge import PlannerRequest
from scene_memory.task_requirements import TaskRequirements, parse_required_plan

VERSION = "task-run-store.v1"
REQUIRED_VERSION = "required-task-run-store.v1"
APPLICATION_ID = 0x47543253
RUN_FIELDS = {field.name for field in fields(TaskRun)}
TABLES = {
    "store_metadata": "CREATE TABLE store_metadata (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version TEXT NOT NULL)",
    "task_runs": "CREATE TABLE task_runs (task_id TEXT PRIMARY KEY NOT NULL, revision INTEGER NOT NULL CHECK (typeof(revision) = 'integer' AND revision >= 0), payload TEXT NOT NULL)",
}


def _text(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonblank original string")


def _revision(value):
    if type(value) is not int or value < 0:
        raise ValueError("revision must be a strict nonnegative integer")


def _strict_json(raw):
    _text(raw)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate payload JSON key")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("non-finite payload JSON constant")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    json.dumps(value, allow_nan=False)
    return value


def _decode(raw: str) -> TaskRun:
    payload = _strict_json(raw)
    if type(payload) is not dict or set(payload) != {"schema_version", "run"} or payload["schema_version"] != VERSION:
        raise ValueError("unknown or malformed task-run-store.v1 envelope")
    data = payload["run"]
    if type(data) is not dict or set(data) != RUN_FIELDS:
        raise ValueError("TaskRun payload fields do not match the frozen schema")
    data = dict(data)
    for key in ("available_skills", "journal"):
        if type(data[key]) is not list or any(type(item) is not str for item in data[key]):
            raise ValueError("immutable sequence payload must be a JSON array of strings")
        data[key] = tuple(data[key])  # Explicit container restoration, no scalar coercion.
    run = TaskRun(**data)  # Public constructor validates request, plan, digests and complete journal.
    return run


def _encode(run: TaskRun) -> tuple[str, TaskRun]:
    _checked(run)  # Check current raw values even after object.__setattr__ bypasses.
    raw = json.dumps({"schema_version": VERSION, "run": asdict(run)}, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False)
    return raw, _decode(raw)  # Capture a validated detached snapshot before any transaction.


@dataclass(frozen=True)
class StoredTask:
    run: TaskRun
    revision: int

    def __post_init__(self):
        _revision(self.revision)
        _checked(self.run)


def _required_revision(value):
    _revision(value)
    if value > 2**63 - 1:
        raise ValueError("SQLite revision capacity exceeded")


def _capture_required(run, requirements):
    if type(run) is not TaskRun or type(requirements) is not TaskRequirements:
        raise ValueError("expected original TaskRun and TaskRequirements")
    try:
        _, captured = _encode(run)  # Reuse the original complete run/journal codec.
        policy = TaskRequirements(requirements.request_digest, requirements.selected_object_id,
                                  requirements.required_skills)
        request = PlannerRequest(captured.instruction, captured.context_json, captured.available_skills)
        parse_required_plan(request, captured.raw_plan, policy)
    except (AttributeError, TypeError, KeyError, OverflowError, UnicodeError) as exc:
        raise ValueError("incomplete or malformed required task binding") from exc
    return captured, policy


def _encode_required(run, requirements):
    captured, policy = _capture_required(run, requirements)
    raw = json.dumps({"schema_version": REQUIRED_VERSION, "run": asdict(captured), "requirements": asdict(policy)},
                     ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return raw, captured, policy


def _decode_required(raw):
    payload = _strict_json(raw)
    if type(payload) is not dict or set(payload) != {"schema_version", "run", "requirements"} or payload["schema_version"] != REQUIRED_VERSION:
        raise ValueError("unknown or malformed required-task-run-store.v1 envelope")
    policy = payload["requirements"]
    if type(policy) is not dict or set(policy) != {"request_digest", "selected_object_id", "required_skills"}:
        raise ValueError("requirements payload fields do not match the frozen schema")
    skills = policy["required_skills"]
    if type(skills) is not list or any(type(skill) is not str for skill in skills):
        raise ValueError("required_skills payload must be a JSON array of strings")
    policy = TaskRequirements(policy["request_digest"], policy["selected_object_id"], tuple(skills))
    run = _decode(json.dumps({"schema_version": VERSION, "run": payload["run"]},
                            ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return _capture_required(run, policy)


@dataclass(frozen=True)
class StoredRequiredTask:
    run: TaskRun
    requirements: TaskRequirements
    revision: int

    def __post_init__(self):
        _required_revision(self.revision)
        run, policy = _capture_required(self.run, self.requirements)
        object.__setattr__(self, "run", run)
        object.__setattr__(self, "requirements", policy)


def _schema(connection):
    if connection.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID or connection.execute("PRAGMA user_version").fetchone()[0] != 1:
        raise ValueError("existing database is not a recognized task store")
    objects = connection.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
    expected = {("table", name, sql) for name, sql in TABLES.items()}
    if set(objects) != expected:
        raise ValueError("unknown task-store database schema; migration/takeover refused")
    if connection.execute("SELECT singleton, schema_version FROM store_metadata").fetchall() != [(1, VERSION)]:
        raise ValueError("unknown task-store metadata version")


def _connect(path, mode):
    connection = sqlite3.connect(path.as_uri() + f"?mode={mode}", uri=True, timeout=0, isolation_level=None)
    connection.execute("PRAGMA trusted_schema = OFF")
    return connection


class TaskRunStore:
    def __init__(self, path):
        if not isinstance(path, (str, Path)) or str(path) in ("", ":memory:"):
            raise ValueError("path must name a caller-owned local database file")
        target = Path(path).resolve()
        self._connection = None
        # O_EXCL distinguishes our new file from an existing empty/foreign file.
        try:
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            created = False
        else:
            os.close(descriptor)
            created = True
        if not created:
            readonly = _connect(target, "ro")
            try:
                try:
                    _schema(readonly)  # Inspect metadata only, never unrelated user records.
                except sqlite3.DatabaseError as exc:
                    raise ValueError("unrecognized or unreadable existing database schema") from exc
            finally:
                readonly.close()
        connection = _connect(target, "rw")
        try:
            if created:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    for sql in TABLES.values():
                        connection.execute(sql)
                    connection.execute("INSERT INTO store_metadata (singleton, schema_version) VALUES (?, ?)", (1, VERSION))
                    connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                    connection.execute("PRAGMA user_version = 1")
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
            _schema(connection)
        except BaseException:
            connection.close()
            raise
        self._connection = connection

    def _open(self):
        if self._connection is None:
            raise ValueError("task store is closed")
        return self._connection

    @contextmanager
    def _transaction(self, *, write):
        connection = self._open()
        connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            _schema(connection)
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _read(self, connection, task_id):
        row = connection.execute("SELECT task_id, revision, payload FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise ValueError("task ID not found")
        _revision(row[1])
        run = _decode(row[2])
        if row[0] != task_id or run.task_id != task_id:
            raise ValueError("stored row and TaskRun task ID disagree")
        return StoredTask(run, row[1])

    def create(self, run: TaskRun) -> StoredTask:
        self._open()
        payload, captured = _encode(run)
        if captured.journal:
            raise ValueError("create accepts only an initial empty-journal TaskRun")
        with self._transaction(write=True) as connection:
            if connection.execute("SELECT 1 FROM task_runs WHERE task_id = ?", (captured.task_id,)).fetchone():
                raise ValueError("task ID already exists; create cannot overwrite")
            connection.execute("INSERT INTO task_runs (task_id, revision, payload) VALUES (?, ?, ?)", (captured.task_id, 0, payload))
        return StoredTask(captured, 0)

    def load(self, task_id: str) -> StoredTask:
        _text(task_id)
        with self._transaction(write=False) as connection:
            stored = self._read(connection, task_id)
        return stored

    def save(self, run: TaskRun, *, expected_revision: int) -> StoredTask:
        self._open()
        _revision(expected_revision)
        payload, captured = _encode(run)
        with self._transaction(write=True) as connection:
            current = self._read(connection, captured.task_id)
            if current.revision != expected_revision:
                raise ValueError("stale task revision; reload explicitly before deriving an update")
            if any(getattr(current.run, key) != getattr(captured, key) for key in RUN_FIELDS - {"journal"}):
                raise ValueError("original task/plan/request binding cannot change")
            old_journal = current.run.journal
            if captured.journal[:len(old_journal)] != old_journal:
                raise ValueError("journal rollback or fork is not an append")
            if captured == current.run:
                return current
            if len(captured.journal) <= len(old_journal):
                raise ValueError("save requires identical state or a strict journal append")
            if current.revision == 2**63 - 1:
                raise ValueError("SQLite revision capacity exceeded")
            revision = current.revision + 1
            updated = connection.execute("UPDATE task_runs SET revision = ?, payload = ? WHERE task_id = ? AND revision = ?",
                                         (revision, payload, captured.task_id, expected_revision))
            if updated.rowcount != 1:
                raise ValueError("task revision changed during save")
            result = StoredTask(captured, revision)
        return result

    def _read_required(self, connection, task_id):
        row = connection.execute("SELECT task_id, revision, payload FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise ValueError("task ID not found")
        _required_revision(row[1])
        run, policy = _decode_required(row[2])
        if row[0] != task_id or run.task_id != task_id:
            raise ValueError("stored row and TaskRun task ID disagree")
        return StoredRequiredTask(run, policy, row[1])

    def create_required(self, run: TaskRun, requirements: TaskRequirements) -> StoredRequiredTask:
        self._open()
        payload, captured, policy = _encode_required(run, requirements)
        if captured.journal:
            raise ValueError("create accepts only an initial empty-journal TaskRun")
        with self._transaction(write=True) as connection:
            if connection.execute("SELECT 1 FROM task_runs WHERE task_id = ?", (captured.task_id,)).fetchone():
                raise ValueError("task ID already exists; create cannot overwrite")
            connection.execute("INSERT INTO task_runs (task_id, revision, payload) VALUES (?, ?, ?)", (captured.task_id, 0, payload))
        return StoredRequiredTask(captured, policy, 0)

    def load_required(self, task_id: str) -> StoredRequiredTask:
        _text(task_id)
        with self._transaction(write=False) as connection:
            stored = self._read_required(connection, task_id)
        return stored

    def save_required(self, run: TaskRun, requirements: TaskRequirements, *, expected_revision: int) -> StoredRequiredTask:
        self._open()
        _required_revision(expected_revision)
        payload, captured, policy = _encode_required(run, requirements)
        with self._transaction(write=True) as connection:
            current = self._read_required(connection, captured.task_id)
            if current.revision != expected_revision:
                raise ValueError("stale task revision; reload explicitly before deriving an update")
            if policy != current.requirements or any(getattr(current.run, key) != getattr(captured, key) for key in RUN_FIELDS - {"journal"}):
                raise ValueError("original task/plan/request/requirements binding cannot change")
            old_journal = current.run.journal
            if captured.journal[:len(old_journal)] != old_journal:
                raise ValueError("journal rollback or fork is not an append")
            if captured == current.run:
                return current
            if len(captured.journal) <= len(old_journal):
                raise ValueError("save requires identical state or a strict journal append")
            if current.revision == 2**63 - 1:
                raise ValueError("SQLite revision capacity exceeded")
            revision = current.revision + 1
            updated = connection.execute("UPDATE task_runs SET revision = ?, payload = ? WHERE task_id = ? AND revision = ?",
                                         (revision, payload, captured.task_id, expected_revision))
            if updated.rowcount != 1:
                raise ValueError("task revision changed during save")
            result = StoredRequiredTask(captured, policy, revision)
        return result

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


__all__ = ["TaskRunStore", "StoredTask", "StoredRequiredTask"]
