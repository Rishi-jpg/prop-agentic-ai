"""Thread-safe persistent-connection SQLite store for leasing, maintenance, and HITL.

Optimizations over per-call connections:
- One persistent WAL write connection guarded by `_write_lock` + `BEGIN IMMEDIATE`.
- Thread-local persistent read connections (PRAGMAs run once per connection, not per query).
- Optional `idempotency_key` (partial UNIQUE index) on mutating tables (`tours`, `work_orders`)
  so retried tool calls return the original row instead of creating duplicates.
- Small repository interface ready to swap for async Postgres (`asyncpg`) in multi-node prod.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional

from pydantic import BaseModel, Field

from src.domain.models import (
    MaintenancePriority,
    PropertyUnit,
    TourBooking,
    UnitStatus,
    WorkOrder,
)

DEFAULT_DB_RELATIVE_PATH = Path("data") / "prop_agentic.db"

DEFAULT_UNITS: tuple[PropertyUnit, ...] = (
    PropertyUnit(
        unit_id="BLDG-A-302",
        building_name="DLF Rose",
        bedrooms=2,
        bathrooms=2.0,
        monthly_rent=2450.0,
        sqft=1050,
        pet_friendly=True,
        couple_friendly=True,
        status=UnitStatus.AVAILABLE,
        available_date="2026-12-01",
    ),
    PropertyUnit(
        unit_id="BLDG-A-105",
        building_name="DLF Rose",
        bedrooms=1,
        bathrooms=1.0,
        monthly_rent=1800.0,
        sqft=720,
        pet_friendly=False,
        couple_friendly=False,
        status=UnitStatus.AVAILABLE,
        available_date="2026-11-25",
    ),
    PropertyUnit(
        unit_id="BLDG-B-401",
        building_name="DLF Rose",
        bedrooms=0,
        bathrooms=1.0,
        monthly_rent=1550.0,
        sqft=540,
        pet_friendly=True,
        couple_friendly=True,
        status=UnitStatus.OCCUPIED,
        available_date=None,
    ),
)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalRecord(BaseModel):
    approval_id: str
    ticket_id: str
    tenant_id: str = "default"
    tool: str
    estimated_cost: float = 0.0
    priority: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    reviewer: Optional[str] = None
    note: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    decided_at: Optional[str] = None


class SQLiteStore:
    """WAL-mode SQLite store with persistent connections and idempotent writes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._write_lock = threading.Lock()
        self._conn_list_lock = threading.Lock()
        self._open_conns: list[sqlite3.Connection] = []
        self._read_local = threading.local()
        self._write_conn: Optional[sqlite3.Connection] = None
        self._closed = False
        self._ensure_initialized()

    def _open_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # Explicit BEGIN / COMMIT transactions
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")  # Safe with WAL, far faster fsyncs
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        with self._conn_list_lock:
            self._open_conns.append(conn)
        return conn

    def _get_write_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SQLiteStore is closed.")
        if self._write_conn is None:
            self._write_conn = self._open_connection()
        return self._write_conn

    def _get_read_conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SQLiteStore is closed.")
        conn: Optional[sqlite3.Connection] = getattr(self._read_local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._read_local.conn = conn
        return conn

    def close(self) -> None:
        """Close all persistent read/write SQLite connections cleanly."""
        with self._write_lock:
            self._closed = True
            self._write_conn = None
            with self._conn_list_lock:
                conns = self._open_conns[:]
                self._open_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if hasattr(self._read_local, "conn"):
            delattr(self._read_local, "conn")

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        yield self._get_read_conn()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._get_write_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def _ensure_column(
        self, conn: sqlite3.Connection, table: str, column: str, definition: str
    ) -> None:
        cols = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _ensure_initialized(self) -> None:
        with self._write() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS units (
                    unit_id TEXT PRIMARY KEY,
                    building_name TEXT NOT NULL,
                    bedrooms INTEGER NOT NULL,
                    bathrooms REAL NOT NULL,
                    monthly_rent REAL NOT NULL,
                    sqft INTEGER NOT NULL,
                    pet_friendly INTEGER NOT NULL,
                    couple_friendly INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    available_date TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tours (
                    booking_id TEXT PRIMARY KEY,
                    unit_id TEXT NOT NULL,
                    prospect_name TEXT NOT NULL,
                    prospect_email TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    status TEXT NOT NULL,
                    idempotency_key TEXT,
                    FOREIGN KEY (unit_id) REFERENCES units(unit_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS work_orders (
                    ticket_id TEXT PRIMARY KEY,
                    unit_id TEXT NOT NULL,
                    tenant_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    estimated_cost REAL NOT NULL,
                    requires_human_approval INTEGER NOT NULL,
                    idempotency_key TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    estimated_cost REAL NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer TEXT,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                )
                """
            )
            # Safe schema evolution if opening an older DB file without idempotency_key
            self._ensure_column(conn, "tours", "idempotency_key", "TEXT")
            self._ensure_column(conn, "work_orders", "idempotency_key", "TEXT")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_tours_idempotency
                ON tours(idempotency_key) WHERE idempotency_key IS NOT NULL
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_work_orders_idempotency
                ON work_orders(idempotency_key) WHERE idempotency_key IS NOT NULL
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_hitl_status_tenant
                ON hitl_approvals(status, tenant_id, created_at)
                """
            )

            count = conn.execute("SELECT COUNT(*) FROM units").fetchone()[0]
            if count == 0:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO units (
                        unit_id, building_name, bedrooms, bathrooms,
                        monthly_rent, sqft, pet_friendly, couple_friendly,
                        status, available_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            u.unit_id,
                            u.building_name,
                            u.bedrooms,
                            u.bathrooms,
                            u.monthly_rent,
                            u.sqft,
                            int(u.pet_friendly),
                            int(u.couple_friendly),
                            u.status.value,
                            u.available_date,
                        )
                        for u in DEFAULT_UNITS
                    ],
                )

    @staticmethod
    def _row_to_unit(row: sqlite3.Row) -> PropertyUnit:
        return PropertyUnit(
            unit_id=row["unit_id"],
            building_name=row["building_name"],
            bedrooms=row["bedrooms"],
            bathrooms=row["bathrooms"],
            monthly_rent=row["monthly_rent"],
            sqft=row["sqft"],
            pet_friendly=bool(row["pet_friendly"]),
            couple_friendly=bool(row["couple_friendly"]),
            status=UnitStatus(row["status"]),
            available_date=row["available_date"],
        )

    @staticmethod
    def _row_to_tour(row: sqlite3.Row) -> TourBooking:
        return TourBooking(
            booking_id=row["booking_id"],
            unit_id=row["unit_id"],
            prospect_name=row["prospect_name"],
            prospect_email=row["prospect_email"],
            scheduled_time=datetime.fromisoformat(row["scheduled_time"]),
            status=row["status"],
        )

    @staticmethod
    def _row_to_work_order(row: sqlite3.Row) -> WorkOrder:
        return WorkOrder(
            ticket_id=row["ticket_id"],
            unit_id=row["unit_id"],
            tenant_name=row["tenant_name"],
            category=row["category"],
            description=row["description"],
            priority=MaintenancePriority(row["priority"]),
            estimated_cost=row["estimated_cost"],
            requires_human_approval=bool(row["requires_human_approval"]),
        )

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=row["approval_id"],
            ticket_id=row["ticket_id"],
            tenant_id=row["tenant_id"],
            tool=row["tool"],
            estimated_cost=row["estimated_cost"],
            priority=row["priority"],
            status=ApprovalStatus(row["status"]),
            reviewer=row["reviewer"],
            note=row["note"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )

    # --- Leasing operations ---

    def search_units(
        self,
        max_rent: float | None = None,
        min_bedrooms: int | None = None,
        pet_friendly: bool | None = None,
        couple_friendly: bool | None = None,
    ) -> list[PropertyUnit]:
        clauses = ["status = ?"]
        params: list[object] = [UnitStatus.AVAILABLE.value]

        if max_rent is not None:
            clauses.append("monthly_rent <= ?")
            params.append(max_rent)
        if min_bedrooms is not None:
            clauses.append("bedrooms >= ?")
            params.append(min_bedrooms)
        if pet_friendly is not None:
            clauses.append("pet_friendly = ?")
            params.append(int(pet_friendly))
        if couple_friendly is not None:
            clauses.append("couple_friendly = ?")
            params.append(int(couple_friendly))

        query = f"SELECT * FROM units WHERE {' AND '.join(clauses)} ORDER BY unit_id"
        with self._read() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_unit(row) for row in rows]

    def get_unit(self, unit_id: str) -> Optional[PropertyUnit]:
        with self._read() as conn:
            row = conn.execute(
                "SELECT * FROM units WHERE unit_id = ?", (unit_id,)
            ).fetchone()
        return self._row_to_unit(row) if row else None

    def save_tour(
        self,
        booking: TourBooking,
        idempotency_key: Optional[str] = None,
    ) -> TourBooking:
        with self._write() as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM tours WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return self._row_to_tour(existing)

            conn.execute(
                """
                INSERT INTO tours (
                    booking_id, unit_id, prospect_name, prospect_email,
                    scheduled_time, status, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    booking.booking_id,
                    booking.unit_id,
                    booking.prospect_name,
                    booking.prospect_email,
                    booking.scheduled_time.isoformat(),
                    booking.status,
                    idempotency_key,
                ),
            )
        return booking

    def get_tour(self, booking_id: str) -> Optional[TourBooking]:
        with self._read() as conn:
            row = conn.execute(
                "SELECT * FROM tours WHERE booking_id = ?", (booking_id,)
            ).fetchone()
        return self._row_to_tour(row) if row else None

    # --- Maintenance operations ---

    def save_work_order(
        self,
        order: WorkOrder,
        idempotency_key: Optional[str] = None,
    ) -> WorkOrder:
        with self._write() as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM work_orders WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return self._row_to_work_order(existing)

            conn.execute(
                """
                INSERT INTO work_orders (
                    ticket_id, unit_id, tenant_name, category,
                    description, priority, estimated_cost,
                    requires_human_approval, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.ticket_id,
                    order.unit_id,
                    order.tenant_name,
                    order.category,
                    order.description,
                    order.priority.value,
                    order.estimated_cost,
                    int(order.requires_human_approval),
                    idempotency_key,
                ),
            )
        return order

    def get_work_order(self, ticket_id: str) -> Optional[WorkOrder]:
        with self._read() as conn:
            row = conn.execute(
                "SELECT * FROM work_orders WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
        return self._row_to_work_order(row) if row else None

    # --- HITL approval queue operations ---

    def enqueue_approval(self, record: ApprovalRecord) -> ApprovalRecord:
        with self._write() as conn:
            conn.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, ticket_id, tenant_id, tool,
                    estimated_cost, priority, status, reviewer,
                    note, created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.approval_id,
                    record.ticket_id,
                    record.tenant_id,
                    record.tool,
                    record.estimated_cost,
                    record.priority,
                    record.status.value,
                    record.reviewer,
                    record.note,
                    record.created_at,
                    record.decided_at,
                ),
            )
        return record

    def get_approval(self, approval_id: str) -> Optional[ApprovalRecord]:
        with self._read() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return self._row_to_approval(row) if row else None

    def list_pending_approvals(
        self, tenant_id: Optional[str] = None
    ) -> list[ApprovalRecord]:
        if tenant_id is not None:
            query = (
                "SELECT * FROM hitl_approvals "
                "WHERE status = ? AND tenant_id = ? ORDER BY created_at"
            )
            params: tuple[object, ...] = (ApprovalStatus.PENDING.value, tenant_id)
        else:
            query = (
                "SELECT * FROM hitl_approvals "
                "WHERE status = ? ORDER BY created_at"
            )
            params = (ApprovalStatus.PENDING.value,)

        with self._read() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_approval(row) for row in rows]

    def decide_approval(
        self,
        approval_id: str,
        decision: ApprovalStatus,
        reviewer: str,
        note: str = "",
    ) -> ApprovalRecord:
        if decision not in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED):
            raise ValueError("Decision must be APPROVED or REJECTED.")

        decided_at = datetime.now(timezone.utc).isoformat()
        with self._write() as conn:
            existing = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if existing is None:
                raise KeyError(f"Approval '{approval_id}' not found.")

            cursor = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = ?, reviewer = ?, note = ?, decided_at = ?
                WHERE approval_id = ? AND status = ?
                """,
                (
                    decision.value,
                    reviewer,
                    note,
                    decided_at,
                    approval_id,
                    ApprovalStatus.PENDING.value,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError(
                    f"Approval '{approval_id}' already decided as '{existing['status']}'."
                )

            updated = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        return self._row_to_approval(updated)


class HITLApprovalQueue:
    """Persistent queue for human-in-the-loop approvals backed by SQLiteStore."""

    def __init__(self, store: Optional[SQLiteStore] = None):
        self._store = store

    @property
    def store(self) -> SQLiteStore:
        return self._store or get_default_store()

    def enqueue(
        self,
        *,
        ticket_id: str,
        tool: str,
        estimated_cost: float,
        priority: str,
        tenant_id: str = "default",
    ) -> ApprovalRecord:
        record = ApprovalRecord(
            approval_id=f"APR-{uuid.uuid4().hex[:8].upper()}",
            ticket_id=ticket_id,
            tenant_id=tenant_id,
            tool=tool,
            estimated_cost=estimated_cost,
            priority=priority,
        )
        return self.store.enqueue_approval(record)

    def get(self, approval_id: str) -> Optional[ApprovalRecord]:
        return self.store.get_approval(approval_id)

    def list_pending(self, tenant_id: Optional[str] = None) -> list[ApprovalRecord]:
        return self.store.list_pending_approvals(tenant_id=tenant_id)

    def decide(
        self,
        approval_id: str,
        decision: ApprovalStatus,
        reviewer: str,
        note: str = "",
    ) -> ApprovalRecord:
        return self.store.decide_approval(
            approval_id=approval_id,
            decision=decision,
            reviewer=reviewer,
            note=note,
        )


_STORE_LOCK = threading.Lock()
_STORES_BY_PATH: dict[Path, SQLiteStore] = {}


def get_default_store() -> SQLiteStore:
    """Return the lazily initialized store for `PROP_AGENTIC_DB_PATH`."""
    raw_path = os.getenv("PROP_AGENTIC_DB_PATH")
    target = Path(raw_path).resolve() if raw_path else DEFAULT_DB_RELATIVE_PATH.resolve()
    with _STORE_LOCK:
        store = _STORES_BY_PATH.get(target)
        if store is None or store._closed:
            store = SQLiteStore(target)
            _STORES_BY_PATH[target] = store
        return store


def close_all_stores() -> None:
    """Close all cached SQLiteStore instances (useful for shutdown/cleanup)."""
    with _STORE_LOCK:
        stores = list(_STORES_BY_PATH.values())
        _STORES_BY_PATH.clear()
    for store in stores:
        store.close()
