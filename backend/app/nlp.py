"""MeetMind NLP engine: extractive summarization and rule-based structured extraction.

Keeps the response schema expected by the FastAPI frontend. This is a lightweight
baseline, not a substitute for a trained/LLM-based information extraction model.
"""
from __future__ import annotations

import math
import re
from typing import Any

import networkx as nx
import numpy as np

STOP_WORDS = frozenset("""
the and for that with this from have has had will are was were into about your our
their they them then than meeting project team today next also can could should would
you we i a an to of in on at is it as be by or if not been being do does did so
just very more most some any all each every other such here there when where how what
which who whom whose why let lets before after during while
""".split())

SPEAKER_RE = re.compile(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*:\s*(.+)$")
BOILERPLATE_RE = re.compile(
    r"^(?:end of meeting|meeting ended|adjourned|transcript end)\.?$", re.I
)
WEEKDAY = r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
MONTH = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
DEADLINE_RE = re.compile(
    rf"\b((?:by|before|due(?:\s+on)?|on|until)\s+(?:{WEEKDAY}|tomorrow|today|EOD|end\s+of\s+(?:the\s+)?(?:day|week|month)|next\s+week|this\s+week|\d{{1,2}}[/-]\d{{1,2}}(?:[/-]\d{{2,4}})?|(?:{MONTH})\s+\d{{1,2}}(?:,?\s*\d{{4}})?)|within\s+(?:\d+|one|two|three|four|five|six|seven)\s+(?:days?|weeks?|hours?))\b",
    re.I,
)

TECH_RE = re.compile(
    r"\b(?:Python|React(?:\.js)?|Next\.js|FastAPI|SQLite|PostgreSQL|SQL|TypeScript|JavaScript|"
    r"Tailwind(?:\s+CSS)?|Docker|AWS|Azure|GCP|PyMuPDF|spaCy|NLTK|Hugging Face|Transformers|"
    r"Scikit-learn|PyTorch|TensorFlow|AI|NLP|API|UI|UX|TXT|PDF|DOCX|JSON|REST)\b", re.I
)
DATE_RE = re.compile(
    rf"\b(?:{WEEKDAY}|today|tomorrow|next\s+week|this\s+week|within\s+\d+\s+(?:days?|weeks?)|"
    rf"\d{{1,2}}[/-]\d{{1,2}}(?:[/-]\d{{2,4}})?|(?:{MONTH})\s+\d{{1,2}}(?:,?\s*\d{{4}})?)\b", re.I
)
ORG_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.-]+(?:\s+[A-Z][A-Za-z0-9&.-]+){0,3}\s+(?:Inc|Corp|Corporation|Ltd|LLC|Labs|Technologies|Systems|Studio|Solutions))\b"
)

TOPIC_GROUPS = {
    "Planning & timeline": ["timeline", "deadline", "schedule", "roadmap", "milestone", "week", "due"],
    "Product & engineering": ["feature", "product", "code", "bug", "development", "test", "api", "design", "dashboard", "database", "ui", "backend", "frontend"],
    "Marketing & growth": ["marketing", "campaign", "customer", "brand", "social", "growth", "sales", "launch"],
    "Budget & resources": ["budget", "cost", "resource", "funding", "expense", "staff", "pricing"],
    "Team & operations": ["team", "meeting", "owner", "workflow", "handoff", "review", "progress"],
}
POSITIVE = set("great good excellent success successful happy progress approve approved confident thanks thank clear improve improved productive agreed ready resolved smooth strong excited".split())
NEGATIVE = set("bad issue issues problem problems risk risks delay delayed blocked blocker concern concerns difficult fail failed failure unhappy confusing error errors bug bugs slow missed overdue".split())

def split_sentences(text: str) -> list[str]:
    """Split transcript while retaining speaker labels."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    result: list[str] = []
    for i, line in enumerate(lines):
        if BOILERPLATE_RE.match(line):
            continue
        # Ignore a short document title/header, but not speaker-labelled lines.
        if i == 0 and len(lines) > 1 and len(line.split()) <= 7 and ":" not in line and not re.search(r"[.!?]$", line):
            continue
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = part.strip()
            if len(part) > 12:
                result.append(part)
    return result

def _body(sentence: str) -> tuple[str | None, str]:
    m = SPEAKER_RE.match(sentence.strip())
    return (m.group(1), m.group(2).strip()) if m else (None, sentence.strip())

def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z]{3,}", text.lower()) if w not in STOP_WORDS]

def _textrank(sentences: list[str]) -> list[tuple[float, int, str]]:
    n = len(sentences)
    if not n:
        return []
    if n == 1:
        return [(1.0, 0, sentences[0])]
    docs = [_tokens(s) for s in sentences]
    vocab: dict[str, int] = {}
    df: dict[str, int] = {}
    for doc in docs:
        for word in set(doc):
            df[word] = df.get(word, 0) + 1
            vocab.setdefault(word, len(vocab))
    if not vocab:
        return [(1.0 / n, i, s) for i, s in enumerate(sentences)]
    matrix = np.zeros((n, len(vocab)), dtype=float)
    for i, doc in enumerate(docs):
        counts: dict[str, int] = {}
        for word in doc:
            counts[word] = counts.get(word, 0) + 1
        for word, count in counts.items():
            matrix[i, vocab[word]] = count / max(1, len(doc)) * (math.log((n + 1) / (df[word] + 1)) + 1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    sim = (matrix / norms) @ (matrix / norms).T
    np.fill_diagonal(sim, 0)
    graph = nx.from_numpy_array(sim)
    try:
        scores = nx.pagerank(graph, max_iter=200) if sim.sum() else {i: 1 / n for i in range(n)}
    except Exception:
        scores = {i: 1 / n for i in range(n)}
    return [(float(scores.get(i, 0)), i, s) for i, s in enumerate(sentences)]


def summarize(text: str, max_sentences: int = 3) -> list[str]:
    """Generate a concise extractive summary of the meeting."""
    sentences = split_sentences(text)

    if not sentences:
        return []

    filler = re.compile(
        r"^(?:good morning|good afternoon|good evening|hello|hi|"
        r"thanks|thank you|okay|ok|perfect|sure|let'?s discuss|"
        r"let'?s review|before we finish)\b",
        re.I
    )

    ranked = _textrank(sentences)
    scored = []

    for base, idx, sentence in ranked:
        _, body = _body(sentence)
        words = re.findall(r"\b\w+\b", body)

        if filler.search(body) or len(words) < 7:
            continue

        score = base

        # Prioritize important meeting outcomes.
        if re.search(
            r"\b(decided|decision|approved|agreed|confirmed|"
            r"selected|finalized|we will use)\b",
            body, re.I
        ):
            score += 0.25

        # Prioritize commitments and responsibilities.
        if re.search(
            r"\b(I will|I'll|we will|we'll|responsible for|"
            r"assigned to|deadline)\b",
            body, re.I
        ):
            score += 0.12

        # Prioritize project-related discussion.
        if re.search(
            r"\b(priority|release|feature|performance|"
            r"complete|deliver|deadline|dashboard|launch)\b",
            body, re.I
        ):
            score += 0.10

        # Avoid overly long sentences.
        if len(words) > 35:
            score -= min(0.15, (len(words) - 35) * 0.004)

        scored.append((score, idx, sentence))

    if not scored:
        return sentences[:max_sentences]

    selected = sorted(
        scored,
        key=lambda item: item[0],
        reverse=True
    )[:max_sentences]

    # Preserve the original meeting order.
    selected.sort(key=lambda item: item[1])

    return [sentence for _, _, sentence in selected]


def extract_key_points(text: str, summary_sents: list[str], max_points: int = 6) -> list[str]:
    sentences = split_sentences(text)
    filler = re.compile(r"^(?:good morning|good afternoon|hello|hi|thanks|thank you|okay|ok|perfect|sure)\b", re.I)
    ranked = _textrank(sentences)
    candidates = [x for x in ranked if x[2] not in summary_sents and not filler.search(_body(x[2])[1])]
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = candidates[:max_points]
    return [x[2] for x in sorted(chosen, key=lambda x: x[1])]

def extract_decisions(text: str) -> list[dict[str, str]]:
    """Extract explicitly confirmed choices; split coordinated choices into separate items."""
    output: list[dict[str, str]] = []
    seen: set[str] = set()
    cues = re.compile(r"\b(?:we have decided to|we decided to|decision is to|we will use|we'll use|agreed to use|agreed on|approved|let'?s include|let'?s go with|we have chosen|we chose|selected)\b", re.I)
    for sentence in split_sentences(text):
        _, body = _body(sentence)
        if not cues.search(body):
            continue
        # Extract the actual choice after a decision phrase.
        m = re.search(r"\b(?:decided to|decision is to|agreed to|let'?s include|let'?s go with|we have chosen|we chose|selected)\s+(.+)", body, re.I)
        content = m.group(1).strip(" .") if m else body
        # A "we will use X for A and Y for B" sentence should yield both choices.
        parts = [content]
        if re.search(r"\bwe will use\b", body, re.I):
            m2 = re.search(r"\bwe will use\s+(.+)", body, re.I)
            if m2:
                content = m2.group(1).strip(" .")
                parts = [content]
                # Split only on a conjunction introducing a second distinct technology/tool.
                split = re.split(r",\s*and\s+|\s+and\s+(?=[A-Z])", content)
                if len(split) > 1:
                    parts = split
        for part in parts:
            part = part.strip(" .")
            if not part:
                continue
            normalized = part.lower()
            if normalized not in seen:
                seen.add(normalized)
                output.append({"decision": part, "evidence": sentence})
    return output[:20]

def _is_explicit_commitment(body: str) -> bool:
    # First-person commitments and explicit assignments only. "Should" is a suggestion,
    # not an assigned action item.
    return bool(re.search(
        r"\b(?:I\s+will|I'll|I\s+am\s+going\s+to|I\s+need\s+to|I\s+must|"
        r"[A-Z][a-z]+\s+will|assigned\s+to|responsible\s+for|has\s+been\s+assigned)\b",
        body
    ))

def extract_actions(text: str) -> list[dict[str, Any]]:
    """Extract explicit commitments; do not convert suggestions or meeting logistics to tasks."""
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for sentence in split_sentences(text):
        speaker, body = _body(sentence)
        if not _is_explicit_commitment(body):
            continue
        # Avoid interpreting "I will..." in generic meeting statements as work when no action verb follows.
        if re.search(r"\b(?:I\s+will|I'll)\s+(?:be|attend|join|see)\b", body, re.I):
            continue
        # Strip speaker prefix from task but retain it in evidence.
        task = body.strip()
        deadline_match = DEADLINE_RE.search(body)
        deadline = deadline_match.group(1).strip() if deadline_match else None
        assignee = speaker
        explicit = re.search(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+will\b", body)
        if explicit:
            assignee = explicit.group(1)
        key = (re.sub(r"\W+", " ", task.lower()).strip(), assignee)
        if key in seen:
            continue
        seen.add(key)
        output.append({
            "task": task,
            "assignee": assignee,
            "deadline": deadline,
            "status": "Open",
            "evidence": sentence,
        })
    return output[:30]

def topics(text: str) -> list[dict[str, Any]]:
    low = text.lower()
    results = []
    for label, words in TOPIC_GROUPS.items():
        matched = []
        hits = 0
        for word in words:
            count = len(re.findall(rf"\b{re.escape(word)}s?\b", low))
            if count:
                matched.append(word)
                hits += count
        if hits:
            results.append({"topic": label, "mentions": hits, "keywords": matched})
    if not results:
        freq: dict[str, int] = {}
        for word in _tokens(text):
            freq[word] = freq.get(word, 0) + 1
        top = sorted(freq, key=freq.get, reverse=True)[:5]
        if top:
            results.append({"topic": "General discussion", "mentions": sum(freq[x] for x in top), "keywords": top})
    return sorted(results, key=lambda x: x["mentions"], reverse=True)[:5]

def sentiment(text: str) -> dict[str, Any]:
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    label = "Positive" if pos > neg else "Negative" if neg > pos else "Neutral"
    breakdown = {"positive": 0, "negative": 0, "neutral": 0}
    for sentence in split_sentences(text):
        tokens = re.findall(r"[a-z]+", sentence.lower())
        p = sum(w in POSITIVE for w in tokens)
        n = sum(w in NEGATIVE for w in tokens)
        breakdown["positive" if p > n else "negative" if n > p else "neutral"] += 1
    return {
        "label": label,
        "positive_cues": pos,
        "negative_cues": neg,
        "breakdown": breakdown,
        "note": "Lightweight lexicon estimate across transcript segments; not a validated emotion model.",
    }

def entities(text: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for pattern, label in ((DATE_RE, "DATE"), (TECH_RE, "TECHNOLOGY")):
        for match in pattern.finditer(text):
            found.append({"text": match.group(0).strip(), "label": label})
    for match in ORG_RE.finditer(text):
        found.append({"text": match.group(1).strip(), "label": "ORGANIZATION"})
    
# Detect speaker names anywhere in the transcript
    for match in re.finditer(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*:",
        text
    ):
        found.append({
            "text": match.group(1),
            "label": "PERSON"
        })

    unique = []
    seen = set()
    for item in found:
        key = (item["text"].lower(), item["label"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:60]




def analyze(text: str) -> dict[str, Any]:
    summary_sents = summarize(text)

    return {
        "summary": summary_sents,
        "key_points": extract_key_points(text, summary_sents),
        "decisions": extract_decisions(text),
        "action_items": extract_actions(text),
        "entities": entities(text),
        "topics": topics(text),
        "sentiment": sentiment(text),
        "meta": {
            "method": "TF-IDF TextRank + commitment/decision rule extraction",
            "notice": "Rule-based extraction; verify decisions, assignees, and deadlines against the transcript.",
        },
    }


import re

def extract_speaker_entities(transcript: str):
    # Detect speaker names before a colon anywhere in the transcript
    speakers = re.findall(
        r"\b([A-Z][a-z]+)\s*:",
        transcript
    )

    entities = []
    seen = set()

    for speaker in speakers:
        if speaker not in seen:
            entities.append({
                "text": speaker,
                "label": "PERSON"
            })
            seen.add(speaker)

    return entities
