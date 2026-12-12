"""FastAPI application for MeetMind meeting transcript ingestion, NLP analysis, and storage."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.nlp import analyze

DB_PATH = Path(os.getenv("MEETMIND_DB_PATH", str(Path(__file__).resolve().parent.parent / "meetmind.db")))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class AnalyzeRequest(BaseModel):
    transcript: str = Field(min_length=30, max_length=200_000)
    title: str = Field(default="Untitled meeting", max_length=200)


class ActionStatusUpdate(BaseModel):
    status: Literal["Open", "Completed"]


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meetings "
            "(id TEXT PRIMARY KEY, title TEXT, created_at TEXT, transcript TEXT, analysis TEXT)"
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MeetMind API",
    version="0.2.0",
    description="Meeting transcript intelligence API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


def _save_meeting(title: str, transcript: str, result: dict) -> dict:
    init_db()
    clean_title = title.strip() or "Untitled meeting"
    mid = str(uuid.uuid4())
    created = datetime.now(timezone.utc).isoformat()
    with db() as conn:
        conn.execute(
            "INSERT INTO meetings VALUES (?,?,?,?,?)",
            (mid, clean_title, created, transcript, json.dumps(result)),
        )
    return {
        "id": mid,
        "title": clean_title,
        "created_at": created,
        "transcript": transcript,
        "analysis": result,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "MeetMind API"}


@app.post("/api/meetings/analyze")
def analyze_meeting(payload: AnalyzeRequest) -> dict:
    transcript = payload.transcript.strip()
    if len(transcript) < 30:
        raise HTTPException(status_code=400, detail="Transcript must contain at least 30 non-whitespace characters.")
    result = analyze(transcript)
    return _save_meeting(payload.title, transcript, result)


@app.post("/api/meetings/upload")
async def upload_meeting(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
) -> dict:
    name = file.filename or "transcript.txt"
    ext = Path(name).suffix.lower()
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum allowed size is 10 MB.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if ext == ".txt":
            text = data.decode("utf-8", errors="replace")
        elif ext == ".pdf":
            import pymupdf

            with pymupdf.open(stream=data, filetype="pdf") as doc:
                text = "\n".join(page.get_text("text", sort=True) for page in doc)
        elif ext == ".docx":
            from docx import Document

            doc = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        else:
            raise HTTPException(status_code=400, detail="Supported formats: TXT, PDF, DOCX")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read document: {exc}")

    cleaned_text = text.strip()
    if len(cleaned_text) < 30:
        raise HTTPException(
            status_code=400,
            detail="Transcript text is too short or could not be extracted (scanned PDFs without selectable text require OCR).",
        )

    resolved_title = (title or "").strip() or Path(name).stem
    result = analyze(cleaned_text)
    return _save_meeting(resolved_title, cleaned_text, result)


@app.get("/api/meetings")
def list_meetings() -> list[dict]:
    init_db()
    with db() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, transcript, analysis FROM meetings ORDER BY created_at DESC"
        ).fetchall()

    items: list[dict] = []
    for row in rows:
        analysis = json.loads(row["analysis"])
        actions = analysis.get("action_items", [])
        open_count = sum(1 for a in actions if a.get("status") != "Completed")
        items.append(
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "word_count": len(row["transcript"].split()),
                "action_item_count": len(actions),
                "open_action_items": open_count,
                "decision_count": len(analysis.get("decisions", [])),
                "sentiment_label": analysis.get("sentiment", {}).get("label", "Neutral"),
            }
        )
    return items


@app.get("/api/dashboard/stats")
def dashboard_stats() -> dict[str, int]:
    init_db()
    with db() as conn:
        rows = conn.execute("SELECT analysis FROM meetings").fetchall()

    total_actions = 0
    completed_actions = 0
    total_decisions = 0
    for row in rows:
        analysis = json.loads(row["analysis"])
        actions = analysis.get("action_items", [])
        total_actions += len(actions)
        completed_actions += sum(1 for a in actions if a.get("status") == "Completed")
        total_decisions += len(analysis.get("decisions", []))

    return {
        "total_meetings": len(rows),
        "total_action_items": total_actions,
        "open_action_items": total_actions - completed_actions,
        "completed_action_items": completed_actions,
        "total_decisions": total_decisions,
    }


@app.get("/api/meetings/{meeting_id}")
def get_meeting(meeting_id: str) -> dict:
    init_db()
    with db() as conn:
        row = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return {
        "id": row["id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "transcript": row["transcript"],
        "analysis": json.loads(row["analysis"]),
    }


@app.delete("/api/meetings/{meeting_id}")
def delete_meeting(meeting_id: str) -> dict[str, str]:
    init_db()
    with db() as conn:
        cur = conn.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return {"status": "deleted", "id": meeting_id}


@app.patch("/api/meetings/{meeting_id}/action-items/{item_index}")
def update_action_item_status(meeting_id: str, item_index: int, payload: ActionStatusUpdate) -> dict:
    init_db()
    with db() as conn:
        row = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Meeting not found")
        analysis = json.loads(row["analysis"])
        actions = analysis.get("action_items", [])
        if item_index < 0 or item_index >= len(actions):
            raise HTTPException(status_code=404, detail="Action item not found")
        actions[item_index]["status"] = payload.status
        analysis["action_items"] = actions
        conn.execute(
            "UPDATE meetings SET analysis=? WHERE id=?",
            (json.dumps(analysis), meeting_id),
        )
    return {
        "id": row["id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "transcript": row["transcript"],
        "analysis": analysis,
    }


@app.get("/")
def home():
    return {
        "message": "MeetMind MVP Backend is running!"
    }