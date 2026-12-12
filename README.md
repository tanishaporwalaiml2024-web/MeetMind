# MeetMind — AI Meeting Intelligence (MVP)

A portfolio-ready starter with a Next.js dashboard and a FastAPI backend. It accepts transcript text or TXT/PDF/DOCX files and provides a baseline extractive summary, decisions, heuristic action items, named-entity heuristics, keyword topics, and a lightweight sentiment estimate. Results are stored in SQLite.

> This is an MVP scaffold, not a production-grade AI system. Extraction is heuristic and must be reviewed. It intentionally avoids inventing an assignee or deadline when the transcript does not explicitly signal one. Upgrade the baseline NLP modules with spaCy/Hugging Face models as a next step.

## Project layout

- `backend/app/nlp.py` — TF-IDF TextRank summarization, action-item/decision/entity/topic/sentiment extraction
- `backend/app/main.py` — FastAPI endpoints, file parsing (TXT/PDF/DOCX), and SQLite persistence
- `backend/tests/test_analysis.py` — unit and persistence tests (`python -m unittest discover -s tests -v`)
- `frontend/` — Next.js 14 dashboard UI with live backend status, history, and task toggling
- `sample_data/sample_transcript.txt` — example transcript

## Run backend (Python 3.11+ recommended)

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs
Health: http://localhost:8000/api/health

## Run frontend (Node 18+)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:3000

Set `NEXT_PUBLIC_API_BASE` if backend is hosted elsewhere (default `http://localhost:8000`).

## API

- `GET /api/health`
- `POST /api/meetings/analyze` — JSON `{ "title": "...", "transcript": "..." }`
- `POST /api/meetings/upload` — multipart file TXT/PDF/DOCX (max 10 MB, optional `title`)
- `GET /api/meetings` — meeting history metadata
- `GET /api/meetings/{meeting_id}` — stored analysis detail
- `DELETE /api/meetings/{meeting_id}` — delete a saved meeting
- `PATCH /api/meetings/{meeting_id}/action-items/{item_index}` — update task status (`Open` / `Completed`)
- `GET /api/dashboard/stats` — aggregated workspace metrics

## Limitations / next development steps

1. Replace extractive sentence scoring with a Hugging Face summarization pipeline and chunk long transcripts.
2. Replace PERSON/DATE regexes with spaCy NER; add evidence spans and confidence scores.
3. Action-item extraction should use a trained model and validation; current regex can produce false positives.
4. Add authentication, workspace scoping, pagination, task edit/status endpoints, and rate limits before deployment.
5. Add comprehensive unit/integration tests and an evaluation set with human-labeled gold outputs.
