"""Baseline NLP analysis engine for MeetMind using TextRank, TF-IDF, and structured extraction."""

from __future__ import annotations

import math
import re
from typing import Any

import networkx as nx
import numpy as np

STOP_WORDS = frozenset(
    "the and for that with this from have has had will are was were into about your our "
    "their they them then than meeting project team today next also can could should would "
    "you we i a an to of in on at is it as be by or if not been being do does did so "
    "just very more most some any all each every other such here there when where how what "
    "which who whom whose why let lets let's before after during while".split()
)

NON_PERSON_CAPITALIZED = frozenset(
    {
        "the", "this", "that", "these", "those", "there", "here", "before", "after",
        "during", "while", "thank", "thanks", "end", "meeting", "weekly", "monthly",
        "daily", "product", "planning", "agreed", "decision", "decisions", "everyone",
        "someone", "anyone", "nobody", "team", "members", "dashboard", "database",
        "notification", "module", "frontend", "backend", "system", "updated", "update",
        "timeline", "roadmap", "summary", "action", "item", "items", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
        "march", "april", "may", "june", "july", "august", "september", "october",
        "november", "december", "today", "tomorrow", "yesterday", "next", "last",
        "please", "however", "therefore", "overall", "finally", "first", "second",
        "third", "let", "lets", "we", "they", "it", "you", "he", "she", "our", "your",
        "engineering", "design", "marketing", "finance", "sales", "operations",
        "api", "ui", "ux", "txt", "pdf", "docx", "json", "sql", "ai", "nlp", "mvp",
    }
)

BOILERPLATE_LINE_RE = re.compile(
    r"^(?:end\s+of\s+meeting|meeting\s+ended|adjourned|transcript\s+end)\.?$",
    re.IGNORECASE,
)

SPEAKER_PREFIX_RE = re.compile(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*:\s*(.+)$")

DEADLINE_RE = re.compile(
    r"\b("
    r"(?:by|before|due(?:\s+on)?|on|until|deadline\s+is)\s+"
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|today|EOD|end\s+of\s+(?:the\s+)?(?:day|week|month)|next\s+week|this\s+week|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s*\d{4})?)"
    r"|within\s+(?:\d+|one|two|three|four|five|six|seven)\s+(?:days?|weeks?|hours?)"
    r"|next\s+week|this\s+week|tomorrow|today"
    r")\b",
    re.IGNORECASE,
)

ACTION_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"will\s+(?:be\s+\w+|prepare|complete|finish|share|send|review|update|build|create|implement|test|launch|handle|deliver|schedule|contact|fix|deploy|write|finalize|work)"
    r"|must\s+(?!have\b)\w+"
    r"|needs?\s+to\s+\w+"
    r"|should\s+(?!show\b|include\b|display\b|be\s+able\b)\w+"
    r"|action\s+item|follow[\s-]up|assigned\s+to|responsible\s+for"
    r"|deadline\s+is|are\s+due\b|is\s+due\b|due\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|today|next\s+week)"
    r")\b",
    re.IGNORECASE,
)

DECISION_CUES_RE = re.compile(
    r"\b(?:decided|decision\s+(?:is|was|to)|agreed(?:\s+to|\s+on)?|approved|we(?:'ll|\s+will)\s+(?:go\s+with|use|keep|adopt)|finalized|confirmed|settled\s+on)\b",
    re.IGNORECASE,
)

META_DECISION_RE = re.compile(r"\b(?:recap\s+our\s+decisions|discuss\s+decisions|review\s+decisions)\b", re.IGNORECASE)

TOPIC_GROUPS: dict[str, list[str]] = {
    "Planning & timeline": ["timeline", "deadline", "schedule", "roadmap", "milestone", "week", "due"],
    "Product & engineering": ["feature", "product", "code", "bug", "development", "test", "api", "design", "dashboard", "database", "ui", "backend", "frontend"],
    "Marketing & growth": ["marketing", "campaign", "customer", "brand", "social", "growth", "sales", "launch"],
    "Budget & resources": ["budget", "cost", "resource", "funding", "expense", "staff", "pricing"],
    "Team & operations": ["team", "meeting", "owner", "workflow", "handoff", "review", "progress"],
}

POSITIVE_WORDS = frozenset(
    {
        "great", "good", "excellent", "success", "successful", "happy", "progress",
        "progressing", "approve", "approved", "confident", "thanks", "thank", "clear",
        "improve", "improved", "productive", "agreed", "ready", "resolved", "smooth",
        "strong", "excited", "win",
    }
)

NEGATIVE_WORDS = frozenset(
    {
        "bad", "issue", "issues", "problem", "problems", "risk", "risks", "delay",
        "delayed", "blocked", "blocker", "concern", "concerns", "difficult", "fail",
        "failed", "failure", "unhappy", "confusing", "error", "errors", "bug", "bugs",
        "slow", "missed", "overdue",
    }
)

TECH_PATTERN = re.compile(
    r"\b(?:Python|React(?:\.js)?|Next\.js|FastAPI|SQLite|PostgreSQL|SQL|TypeScript|JavaScript|"
    r"Tailwind(?:\s+CSS)?|Docker|AWS|Azure|GCP|PyMuPDF|spaCy|NLTK|Hugging\s+Face|Transformers|"
    r"Scikit-learn|PyTorch|TensorFlow|AI|NLP|API|UI|UX|TXT|PDF|DOCX|JSON|REST)\b"
)

DATE_PATTERN = re.compile(
    r"\b(?:"
    r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"today|tomorrow|next\s+week|this\s+week|within\s+(?:\d+|one|two|three|four|five)\s+(?:days?|weeks?)|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s*\d{4})?"
    r")\b",
    re.IGNORECASE,
)

ORG_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&.-]+(?:\s+[A-Z][A-Za-z0-9&.-]+){0,3}\s+(?:Inc|Corp|Corporation|Ltd|LLC|Labs|Technologies|Systems|Studio|Solutions))\b"
)


def split_sentences(text: str) -> list[str]:
    """Split transcript text into clean sentence units while filtering boilerplate lines."""
    cleaned_lines: list[str] = []
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    for idx, line in enumerate(raw_lines):
        if BOILERPLATE_LINE_RE.match(line):
            continue
        # Skip a short standalone title header on line 0 (no terminal punctuation or speaker colon).
        if idx == 0 and len(raw_lines) > 1 and len(line.split()) <= 6 and ":" not in line and not re.search(r"[.!?]$", line):
            continue
        cleaned_lines.append(line)

    result: list[str] = []
    for line in cleaned_lines:
        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            s = part.strip()
            if len(s) > 15:
                result.append(s)
    return result


def _tokenize_content(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def _score_sentences_textrank(sents: list[str]) -> list[tuple[float, int, str]]:
    """Rank sentences using TF-IDF cosine similarity and TextRank PageRank."""
    n = len(sents)
    if n == 0:
        return []
    if n == 1:
        return [(1.0, 0, sents[0])]

    docs = [_tokenize_content(s) for s in sents]
    vocab: dict[str, int] = {}
    df: dict[str, int] = {}
    for tokens in docs:
        for tok in set(tokens):
            df[tok] = df.get(tok, 0) + 1
            if tok not in vocab:
                vocab[tok] = len(vocab)

    if not vocab:
        return [(1.0 / (i + 1), i, s) for i, s in enumerate(sents)]

    matrix = np.zeros((n, len(vocab)), dtype=float)
    for i, tokens in enumerate(docs):
        if not tokens:
            continue
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        for tok, count in tf.items():
            idf = math.log((n + 1) / (df[tok] + 1)) + 1.0
            matrix[i, vocab[tok]] = (count / len(tokens)) * idf

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = matrix / norms
    sim = normed @ normed.T
    np.fill_diagonal(sim, 0.0)

    graph = nx.from_numpy_array(sim)
    try:
        scores = nx.pagerank(graph, max_iter=200) if sim.sum() > 0 else {i: 1.0 / n for i in range(n)}
    except Exception:
        scores = {i: 1.0 / n for i in range(n)}

    return [(float(scores.get(i, 0.0)), i, sents[i]) for i in range(n)]


def summarize(text: str, max_sentences: int = 4) -> list[str]:
    """Generate an extractive summary using TF-IDF + TextRank while preserving sentence order."""
    sents = split_sentences(text)
    if not sents:
        return []
    if len(sents) <= max_sentences:
        return sents
    ranked = _score_sentences_textrank(sents)
    chosen = sorted(sorted(ranked, key=lambda x: x[0], reverse=True)[:max_sentences], key=lambda x: x[1])
    return [item[2] for item in chosen]


def extract_key_points(text: str, summary_sents: list[str], max_points: int = 6) -> list[str]:
    """Return high-signal discussion points, prioritizing non-duplicate informative sentences."""
    sents = split_sentences(text)
    if not sents:
        return []
    summary_set = set(summary_sents)
    ranked = sorted(_score_sentences_textrank(sents), key=lambda x: x[0], reverse=True)
    non_dup = [item for item in ranked if item[2] not in summary_set]
    selected = non_dup[:max_points] if len(non_dup) >= 2 else ranked[:max_points]
    selected_ordered = sorted(selected, key=lambda x: x[1])
    return [item[2] for item in selected_ordered]


def _extract_assignee(clause: str, speaker: str | None) -> str | None:
    """Extract an explicit person name responsible for a task without guessing."""
    explicit_patterns = [
        re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\s+(?:will|must|needs?\s+to|should)\b"),
        re.compile(r"\bassigned\s+to\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b", re.IGNORECASE),
    ]
    for pat in explicit_patterns:
        match = pat.search(clause)
        if match:
            candidate = match.group(1).strip()
            parts = [p.lower() for p in candidate.split()]
            if not any(p in NON_PERSON_CAPITALIZED for p in parts):
                return candidate

    if speaker and re.search(r"\b(?:I\s+will|I'll|I\s+need\s+to|I\s+must)\b", clause):
        if speaker.lower() not in NON_PERSON_CAPITALIZED:
            return speaker
    return None


def _split_action_clauses(sentence: str) -> list[str]:
    """Split multi-task recap sentences into individual task clauses when multiple deadlines/verbs occur."""
    body = sentence
    speaker_match = SPEAKER_PREFIX_RE.match(sentence)
    if speaker_match:
        body = speaker_match.group(2).strip()

    # Only split when there are at least 2 distinct deadline cues or modal commitments in one sentence.
    deadline_hits = list(DEADLINE_RE.finditer(body))
    if len(deadline_hits) >= 2:
        parts = re.split(r",\s+(?:and\s+)?|\s+and\s+", body)
        clauses = [p.strip().rstrip(".,;") for p in parts if len(p.strip()) > 12]
        if len(clauses) >= 2:
            return clauses
    return [sentence]


def extract_actions(text: str) -> list[dict[str, Any]]:
    """Extract explicit action items, assignees, and deadlines with supporting transcript evidence."""
    out: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()

    for sent in split_sentences(text):
        if META_DECISION_RE.search(sent):
            # A recap lead-in sentence may have clauses after it; split still checks the full text.
            pass
        speaker_match = SPEAKER_PREFIX_RE.match(sent)
        speaker = speaker_match.group(1) if speaker_match else None

        clauses = _split_action_clauses(sent)
        for clause in clauses:
            if META_DECISION_RE.search(clause) and not DEADLINE_RE.search(clause):
                continue
            if not ACTION_TRIGGER_RE.search(clause):
                continue
            normalized = clause.lower().strip()
            if normalized in seen_tasks:
                continue
            seen_tasks.add(normalized)

            assignee = _extract_assignee(clause, speaker)
            deadline_match = DEADLINE_RE.search(clause)
            deadline = deadline_match.group(1).strip() if deadline_match else None
            out.append(
                {
                    "task": clause,
                    "assignee": assignee,
                    "deadline": deadline,
                    "status": "Open",
                    "evidence": sent,
                }
            )
    return out[:30]


def extract_decisions(text: str) -> list[dict[str, str]]:
    """Extract confirmed decisions while filtering out meta-references like 'recap our decisions'."""
    decisions: list[dict[str, str]] = []
    for sent in split_sentences(text):
        if META_DECISION_RE.search(sent):
            continue
        if DECISION_CUES_RE.search(sent):
            decisions.append({"decision": sent, "evidence": sent})
    return decisions[:20]


def topics(text: str) -> list[dict[str, Any]]:
    """Identify meeting topics using word-boundary keyword matching plus dynamic TF keywords."""
    low = text.lower()
    results: list[dict[str, Any]] = []
    for label, words in TOPIC_GROUPS.items():
        matched_words: list[str] = []
        hits = 0
        for word in words:
            matches = re.findall(rf"\b{re.escape(word)}s?\b", low)
            if matches:
                hits += len(matches)
                matched_words.append(word)
        if hits:
            results.append({"topic": label, "mentions": hits, "keywords": matched_words})

    if not results:
        tokens = _tokenize_content(text)
        freq: dict[str, int] = {}
        for tok in tokens:
            freq[tok] = freq.get(tok, 0) + 1
        top_terms = [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:5]]
        if top_terms:
            results.append({"topic": "General discussion", "mentions": sum(freq[w] for w in top_terms), "keywords": top_terms})

    return sorted(results, key=lambda x: x["mentions"], reverse=True)[:5]


def sentiment(text: str) -> dict[str, Any]:
    """Compute lexicon-based sentiment cues and sentence-level distribution."""
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE_WORDS for w in words)
    neg = sum(w in NEGATIVE_WORDS for w in words)
    label = "Positive" if pos > neg else "Negative" if neg > pos else "Neutral"

    breakdown = {"positive": 0, "negative": 0, "neutral": 0}
    for sent in split_sentences(text):
        s_words = re.findall(r"[a-z]+", sent.lower())
        s_pos = sum(w in POSITIVE_WORDS for w in s_words)
        s_neg = sum(w in NEGATIVE_WORDS for w in s_words)
        if s_pos > s_neg:
            breakdown["positive"] += 1
        elif s_neg > s_pos:
            breakdown["negative"] += 1
        else:
            breakdown["neutral"] += 1

    return {
        "label": label,
        "positive_cues": pos,
        "negative_cues": neg,
        "breakdown": breakdown,
        "note": "Lightweight lexicon estimate across transcript segments; not a validated emotion model.",
    }


def entities(text: str) -> list[dict[str, str]]:
    """Extract DATE, TECHNOLOGY, ORGANIZATION, and PERSON entities without false sentence-starter hits."""
    found: list[dict[str, str]] = []

    for match in DATE_PATTERN.finditer(text):
        found.append({"text": match.group(0).strip(), "label": "DATE"})

    for match in TECH_PATTERN.finditer(text):
        found.append({"text": match.group(0).strip(), "label": "TECHNOLOGY"})

    for match in ORG_PATTERN.finditer(text):
        found.append({"text": match.group(1).strip(), "label": "ORGANIZATION"})

    tech_lower = {e["text"].lower() for e in found if e["label"] == "TECHNOLOGY"}
    date_lower = {e["text"].lower() for e in found if e["label"] == "DATE"}

    # High-confidence people from speaker labels ("Sarah: ...")
    for line in text.splitlines():
        sm = SPEAKER_PREFIX_RE.match(line.strip())
        if sm:
            name = sm.group(1).strip()
            parts = [p.lower() for p in name.split()]
            if not any(p in NON_PERSON_CAPITALIZED for p in parts):
                found.append({"text": name, "label": "PERSON"})

    # People explicitly referenced in action items or prepositional phrases ("with Priya", "Rahul needs to")
    person_contexts = [
        re.compile(r"\b([A-Z][a-z]{2,}(?:[ \t]+[A-Z][a-z]{2,})?)[ \t]+(?:will|must|needs?[ \t]+to|should|agreed|confirmed)\b"),
        re.compile(r"\b(?:to|with|from|by|ask|thank)[ \t]+([A-Z][a-z]{2,}(?:[ \t]+[A-Z][a-z]{2,})?)\b"),
    ]
    for pat in person_contexts:
        for match in pat.finditer(text):
            val = match.group(1).strip()
            parts = [p.lower() for p in val.split()]
            if any(p in NON_PERSON_CAPITALIZED for p in parts):
                continue
            if val.lower() in tech_lower or val.lower() in date_lower:
                continue
            found.append({"text": val, "label": "PERSON"})

    unique: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in found:
        key = (item["text"], item["label"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:60]


def analyze(text: str) -> dict[str, Any]:
    """Run the complete MeetMind NLP analysis pipeline on a transcript."""
    summary_sents = summarize(text)
    key_points_list = extract_key_points(text, summary_sents)
    return {
        "summary": summary_sents,
        "key_points": key_points_list,
        "decisions": extract_decisions(text),
        "action_items": extract_actions(text),
        "entities": entities(text),
        "topics": topics(text),
        "sentiment": sentiment(text),
        "meta": {
            "method": "TF-IDF TextRank + structured NLP extraction",
            "notice": "Verify extracted items. Assignees and deadlines remain null when not explicitly stated.",
        },
    }
