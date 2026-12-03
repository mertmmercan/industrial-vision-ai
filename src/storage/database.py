"""Inspection records (PostgreSQL in production, SQLite for local development).

All queries go through the SQLAlchemy ORM / expression API with bound parameters; no SQL is built
from strings.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text, case, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from src.reporting.schemas import InspectionReport, InspectionStatus, InspectionSummary, ProductStats


class Base(DeclarativeBase):
    pass


class InspectionRecord(Base):
    __tablename__ = "inspections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    product_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    anomaly_score: Mapped[float] = mapped_column(Float)
    defect_type: Mapped[str] = mapped_column(String(32))
    report_json: Mapped[str] = mapped_column(Text)
    has_images: Mapped[int] = mapped_column(Integer, default=0)
    api_key_id: Mapped[str] = mapped_column(String(16))  # audit trail (non-secret identifier)


class InspectionRepository:
    def __init__(self, url: str) -> None:
        kwargs: dict = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self._engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self._engine)
        self._session = sessionmaker(self._engine, expire_on_commit=False)

    def save(self, report: InspectionReport, api_key_id: str, has_images: bool) -> None:
        rec = InspectionRecord(
            id=report.inspection_id,
            product_id=report.product_id,
            created_at=report.created_at,
            status=report.inspection_status.value,
            anomaly_score=report.anomaly_score,
            defect_type=report.defect.type.value if report.defect else "none",
            report_json=report.model_dump_json(),
            has_images=int(has_images),
            api_key_id=api_key_id[:16],
        )
        with self._session.begin() as s:
            s.add(rec)

    def get(self, inspection_id: uuid.UUID) -> tuple[InspectionReport, bool] | None:
        with self._session() as s:
            rec = s.get(InspectionRecord, str(inspection_id))
            if rec is None:
                return None
            return InspectionReport.model_validate_json(rec.report_json), bool(rec.has_images)

    def list(self, limit: int, offset: int, product_id: str | None = None,
             status: InspectionStatus | None = None) -> list[InspectionSummary]:
        stmt = select(InspectionRecord).order_by(InspectionRecord.created_at.desc())
        if product_id:
            stmt = stmt.where(InspectionRecord.product_id == product_id)
        if status:
            stmt = stmt.where(InspectionRecord.status == status.value)
        stmt = stmt.limit(limit).offset(offset)
        with self._session() as s:
            rows = s.scalars(stmt).all()
        return [
            InspectionSummary(
                inspection_id=r.id, product_id=r.product_id, created_at=r.created_at,
                inspection_status=InspectionStatus(r.status), anomaly_score=r.anomaly_score,
                defect_type=r.defect_type,
            )
            for r in rows
        ]

    def stats(self, limit: int) -> list[ProductStats]:
        def count_status(st: InspectionStatus):
            return func.sum(case((InspectionRecord.status == st.value, 1), else_=0))

        stmt = (
            select(
                InspectionRecord.product_id,
                func.count(),
                count_status(InspectionStatus.PASS),
                count_status(InspectionStatus.REVIEW_REQUIRED),
                count_status(InspectionStatus.REJECT),
                func.avg(InspectionRecord.anomaly_score),
            )
            .group_by(InspectionRecord.product_id)
            .order_by(func.count().desc())
            .limit(limit)
        )
        with self._session() as s:
            rows = s.execute(stmt).all()
        return [
            ProductStats(product_id=p, total=t, passed=int(a or 0), review_required=int(b or 0),
                         rejected=int(c or 0), mean_anomaly_score=round(float(m or 0.0), 4))
            for p, t, a, b, c, m in rows
        ]

    def dispose(self) -> None:
        self._engine.dispose()
