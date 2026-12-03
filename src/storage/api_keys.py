"""Machine API keys, stored in the database.

Key format:  iva_<key_id: 12 hex>_<secret: 43 url-safe chars = 256 bits>

* Only SHA-256 of the full key is stored. The key is shown once, at creation; it cannot be recovered.
  (A fast hash is appropriate here: the secret is 256 random bits, not a human password.)
* ``key_id`` is a public identifier used for lookup, logs and audit; the secret part is compared in
  constant time.
* Scopes: ``inspect`` (submit images) and ``read`` (reports, images, stats).
* Revocation and expiry take effect on the next request; no restart needed.
* There is deliberately no HTTP endpoint for key management: keys are managed with the CLI
  (``python -m src.security.keys``) on the server, which keeps that power off the network.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import DateTime, String, create_engine, func, select, update
from sqlalchemy.orm import Mapped, mapped_column, sessionmaker

from src.storage.database import Base

SCOPES = ("inspect", "read")
KEY_ID_RE = re.compile(r"^[0-9a-f]{12}$")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_KEY_RE = re.compile(r"^iva_([0-9a-f]{12})_([A-Za-z0-9_-]{43})$")
_MAX_PRESENTED_LEN = 128
LAST_USED_RESOLUTION = timedelta(minutes=5)   # bounds DB writes per key
_DUMMY_HASH = "0" * 64


class APIKeyRecord(Base):
    __tablename__ = "api_keys"

    key_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    key_hash: Mapped[str] = mapped_column(String(64))
    scopes: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


@dataclass(frozen=True)
class KeyPrincipal:
    """The authenticated caller."""

    key_id: str
    name: str
    scopes: frozenset[str]


@dataclass(frozen=True)
class KeyInfo:
    key_id: str
    name: str
    scopes: tuple[str, ...]
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None

    def status(self, now: datetime | None = None) -> str:
        now = now or datetime.now(UTC)
        if self.revoked_at is not None and self.revoked_at <= now:
            return "revoked"
        if self.expires_at is not None and self.expires_at <= now:
            return "expired"
        return "active"


class KeyStoreError(ValueError):
    """Invalid key-management request (safe to show to the operator)."""


def _utc(dt: datetime | None) -> datetime | None:
    # SQLite returns naive datetimes; everything we store is UTC.
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def is_well_formed(presented: str | None) -> bool:
    """Cheap syntax check (no database access)."""
    return bool(presented) and len(presented) <= _MAX_PRESENTED_LEN and _KEY_RE.match(presented) is not None


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _normalise_scopes(scopes: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    result = tuple(sorted(set(scopes)))
    if not result or any(s not in SCOPES for s in result):
        raise KeyStoreError(f"scopes must be a non-empty subset of {SCOPES}")
    return result


def _info(rec: APIKeyRecord) -> KeyInfo:
    return KeyInfo(
        key_id=rec.key_id,
        name=rec.name,
        scopes=tuple(rec.scopes.split(",")),
        created_at=_utc(rec.created_at),
        expires_at=_utc(rec.expires_at),
        revoked_at=_utc(rec.revoked_at),
        last_used_at=_utc(rec.last_used_at),
    )


class APIKeyStore:
    def __init__(self, url: str) -> None:
        kwargs: dict = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self._engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self._engine, tables=[APIKeyRecord.__table__])
        self._session = sessionmaker(self._engine, expire_on_commit=False)

    # ------------------------------------------------------------------ management (CLI)

    def create(self, name: str, scopes: list[str] | tuple[str, ...],
               expires_in: timedelta | None) -> tuple[str, KeyInfo]:
        """Create a key. Returns (plaintext key - show it once, never store it, KeyInfo)."""
        if not NAME_RE.match(name or ""):
            raise KeyStoreError("name may contain only letters, digits, '_', '-', '.' (max 64)")
        scope_tuple = _normalise_scopes(scopes)
        if expires_in is not None and expires_in <= timedelta(0):
            raise KeyStoreError("expiry must be in the future")
        now = datetime.now(UTC)
        for _ in range(5):  # key_id collision is astronomically unlikely; retry anyway
            key_id = secrets.token_hex(6)
            key = f"iva_{key_id}_{secrets.token_urlsafe(32)}"
            rec = APIKeyRecord(
                key_id=key_id, name=name, key_hash=_hash(key), scopes=",".join(scope_tuple),
                created_at=now, expires_at=now + expires_in if expires_in else None,
            )
            with self._session.begin() as s:
                if s.get(APIKeyRecord, key_id) is not None:
                    continue
                s.add(rec)
            return key, _info(rec)
        raise KeyStoreError("could not allocate a unique key id")

    def list(self) -> list[KeyInfo]:
        with self._session() as s:
            rows = s.scalars(select(APIKeyRecord).order_by(APIKeyRecord.name, APIKeyRecord.created_at)).all()
        return [_info(r) for r in rows]

    def _active_filter(self, now: datetime):
        # A key in a rotation grace period has revoked_at in the future and is still active.
        return (
            (APIKeyRecord.revoked_at.is_(None)) | (APIKeyRecord.revoked_at > now),
            (APIKeyRecord.expires_at.is_(None)) | (APIKeyRecord.expires_at > now),
        )

    def revoke(self, name_or_id: str, at: datetime | None = None) -> int:
        """Revoke active key(s) by key_id or by name. Returns how many were revoked."""
        now = datetime.now(UTC)
        at = at or now
        column = APIKeyRecord.key_id if KEY_ID_RE.match(name_or_id) else APIKeyRecord.name
        if column is APIKeyRecord.name and not NAME_RE.match(name_or_id):
            raise KeyStoreError("invalid key name or id")
        with self._session.begin() as s:
            result = s.execute(
                update(APIKeyRecord)
                .where(column == name_or_id, *self._active_filter(now))
                .values(revoked_at=at)
            )
        return int(result.rowcount or 0)

    def rotate(self, name: str, expires_in: timedelta | None, grace: timedelta) -> tuple[str, KeyInfo, int]:
        """Issue a new key with the same name/scopes; old active keys stop working after ``grace``."""
        now = datetime.now(UTC)
        with self._session() as s:
            active = s.scalars(
                select(APIKeyRecord).where(APIKeyRecord.name == name, *self._active_filter(now))
            ).all()
        if not active:
            raise KeyStoreError(f"no active key named {name!r}")
        scopes = sorted({sc for rec in active for sc in rec.scopes.split(",")})
        key, info = self.create(name, scopes, expires_in)
        retired = 0
        for rec in active:
            retired += self.revoke(rec.key_id, at=now + grace)
        return key, info, retired

    def active_count(self) -> int:
        now = datetime.now(UTC)
        with self._session() as s:
            return int(s.scalar(select(func.count()).select_from(APIKeyRecord).where(*self._active_filter(now))))

    # ------------------------------------------------------------------ authentication (API)

    def verify(self, presented: str | None) -> KeyPrincipal | None:
        """Return the principal for a valid, active key; otherwise None. Never raises on bad input."""
        if not is_well_formed(presented):
            return None
        m = _KEY_RE.match(presented)
        digest = _hash(presented)
        now = datetime.now(UTC)
        with self._session() as s:
            rec = s.get(APIKeyRecord, m.group(1))
            if rec is None:
                hmac.compare_digest(digest, _DUMMY_HASH)  # same work as the "found" path
                return None
            if not hmac.compare_digest(digest, rec.key_hash):
                return None
            info = _info(rec)
            if info.status(now) != "active":
                return None
            if info.last_used_at is None or now - info.last_used_at > LAST_USED_RESOLUTION:
                s.execute(update(APIKeyRecord).where(APIKeyRecord.key_id == rec.key_id).values(last_used_at=now))
                s.commit()
        return KeyPrincipal(key_id=info.key_id, name=info.name, scopes=frozenset(info.scopes))

    def dispose(self) -> None:
        self._engine.dispose()
