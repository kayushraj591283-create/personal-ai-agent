from datetime import datetime
from typing import Generator, Optional

from sqlmodel import Field, Session, SQLModel, create_engine

from dotenv import load_dotenv
import os

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./agent.db")

# Render sometimes provides postgres://; SQLAlchemy expects postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# SQLite needs check_same_thread=False for FastAPI's threaded usage.
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine_kwargs = {"echo": False, "connect_args": connect_args}
# Avoid stale connections on hosted Postgres (Render).
if DATABASE_URL.startswith("postgresql"):
    engine_kwargs["pool_pre_ping"] = True

engine = create_engine(DATABASE_URL, **engine_kwargs)


class DailyLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    activity: str = Field(index=True)
    category: str = Field(index=True)
    minutes: int
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)


class StudyNote(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    topic: str = Field(index=True)
    content_md: str
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)


class PendingIgReply(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    sender_id: str = Field(index=True)
    incoming_text: str
    draft_reply: str
    status: str = Field(default="pending", index=True)  # pending | sent | ignored
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)


class StudyReview(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    note_id: int = Field(index=True, unique=True)
    ease_factor: float = Field(default=2.5)
    interval_days: int = Field(default=1)
    repetitions: int = Field(default=0)
    next_review_at: datetime = Field(default_factory=datetime.utcnow, index=True)
    last_reviewed_at: Optional[datetime] = Field(default=None)


class AgentTask(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    goal: str = Field(index=True)
    status: str = Field(default="pending", index=True)  # pending | running | done | failed
    steps_taken: int = Field(default=0)
    result_summary: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)
    completed_at: Optional[datetime] = Field(default=None)


def create_db_and_tables() -> None:
    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session
