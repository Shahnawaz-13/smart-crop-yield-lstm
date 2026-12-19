import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from dotenv import load_dotenv
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from configs.config import SQLITE_DB_URL

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "crop_yield_db")


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    state: Mapped[str] = mapped_column(String(80))
    district: Mapped[str] = mapped_column(String(80))
    crop: Mapped[str] = mapped_column(String(60))
    season: Mapped[str] = mapped_column(String(40))
    area: Mapped[float] = mapped_column(Float)
    lstm_yield: Mapped[float] = mapped_column(Float)
    xgboost_yield: Mapped[float] = mapped_column(Float)
    confidence_low: Mapped[float] = mapped_column(Float)
    confidence_high: Mapped[float] = mapped_column(Float)
    confidence_score: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(20), default="1.0.0")
    top_drivers_json: Mapped[str] = mapped_column(Text, default="[]")

    def to_dict(self) -> Dict:
        return {
            "id": str(self.id),
            "timestamp": self.timestamp.isoformat(),
            "state": self.state,
            "district": self.district,
            "crop": self.crop,
            "season": self.season,
            "area": self.area,
            "lstm_yield": self.lstm_yield,
            "xgboost_yield": self.xgboost_yield,
            "confidence_low": self.confidence_low,
            "confidence_high": self.confidence_high,
            "confidence_score": self.confidence_score,
            "model_version": self.model_version,
            "top_drivers": json.loads(self.top_drivers_json or "[]"),
        }


# SQLite Engine (default local backend)
engine = create_engine(SQLITE_DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def _get_mongo_collection():
    from pymongo import MongoClient

    client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    return client[MONGODB_DB_NAME]["prediction_history"]


def init_db() -> None:
    """Create SQLite tables if MongoDB Atlas is not configured."""
    if not MONGODB_URI:
        Base.metadata.create_all(bind=engine)


def save_prediction(payload: Dict) -> Dict:
    """Persist a prediction record to MongoDB Atlas (if set) or SQLite."""
    now = datetime.now(timezone.utc)

    if MONGODB_URI:
        col = _get_mongo_collection()
        doc = {
            **payload,
            "timestamp": now.isoformat(),
        }
        res = col.insert_one(doc)
        doc["id"] = str(res.inserted_id)
        doc.pop("_id", None)
        return doc

    with SessionLocal() as session:
        rec = PredictionRecord(
            timestamp=now,
            state=payload["state"],
            district=payload["district"],
            crop=payload["crop"],
            season=payload["season"],
            area=float(payload["area"]),
            lstm_yield=float(payload["lstm_yield"]),
            xgboost_yield=float(payload["xgboost_yield"]),
            confidence_low=float(payload["confidence_low"]),
            confidence_high=float(payload["confidence_high"]),
            confidence_score=float(payload["confidence_score"]),
            model_version=payload.get("model_version", "1.0.0"),
            top_drivers_json=json.dumps(payload.get("top_drivers", [])),
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec.to_dict()


def get_prediction_history(limit: int = 50, crop: Optional[str] = None) -> List[Dict]:
    """Retrieve most recent predictions, optionally filtered by crop."""
    if MONGODB_URI:
        col = _get_mongo_collection()
        query = {"crop": crop} if crop else {}
        cursor = col.find(query).sort("timestamp", -1).limit(limit)
        out = []
        for doc in cursor:
            doc["id"] = str(doc.pop("_id"))
            out.append(doc)
        return out

    with SessionLocal() as session:
        stmt = session.query(PredictionRecord)
        if crop:
            stmt = stmt.filter(PredictionRecord.crop == crop)
        rows = stmt.order_by(desc(PredictionRecord.timestamp)).limit(limit).all()
        return [r.to_dict() for r in rows]


if __name__ == "__main__":
    init_db()
    backend = "MongoDB Atlas" if MONGODB_URI else f"SQLite ({SQLITE_DB_URL})"
    print(f"Database initialized successfully -> {backend}")
    print(f"Existing history records: {len(get_prediction_history())}")