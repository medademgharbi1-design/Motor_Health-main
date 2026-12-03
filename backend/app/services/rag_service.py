"""Maintenance assistant: local document retrieval + optional Groq LLM.

Retrieval is a transparent keyword-overlap ranking (no embedding model to download).
When a prediction is attached, the predicted fault's vocabulary is added to the query so
the matching section of the guide is retrieved first. Without ``GROQ_API_KEY`` (or if the
LLM call fails) the API answers in a clearly labelled offline mode built from the
retrieved excerpts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ..schemas.rag import RagRequest, RagResponse, RagSource

logger = logging.getLogger(__name__)

CLASS_TERMS = {
    "sain": ["healthy", "sain", "reference", "routine"],
    "usure_roulements": ["bearing", "bearings", "wear", "usure", "roulements"],
    "surchauffe": ["overheating", "temperature", "surchauffe", "cooling", "refroidissement"],
    "desequilibre": ["unbalance", "imbalance", "desequilibre", "balourd", "vibration"],
    "surcharge": ["overload", "surcharge", "load", "charge", "current", "courant"],
}
CLASS_NAMES = {
    "en": {"sain": "Healthy", "usure_roulements": "Bearing wear", "surchauffe": "Overheating",
           "desequilibre": "Unbalance", "surcharge": "Overload"},
    "fr": {"sain": "Sain", "usure_roulements": "Usure des roulements", "surchauffe": "Surchauffe",
           "desequilibre": "Déséquilibre", "surcharge": "Surcharge"},
}
STOPWORDS = {
    "what", "which", "when", "where", "with", "from", "that", "this", "there", "their", "about", "should",
    "would", "could", "have", "does", "into", "your", "motor", "quel", "quels", "quelle", "quelles",
    "comment", "pour", "dans", "avec", "sont", "est-ce", "cette", "votre", "moteur", "faire", "faut",
}
CONTEXT_WEIGHT = 0.35  # weight of the attached prediction's vocabulary vs. the question's words
FR_MARKERS = {"les", "des", "une", "est", "pour", "dans", "avec", "sur", "aux", "du", "la", "le", "et"}
EN_MARKERS = {"the", "and", "with", "for", "from", "are", "this", "that", "of", "to", "is"}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", _normalize(text))
    return {w for w in words if len(w) > 3 and w not in STOPWORDS}


def _excerpt(text: str, limit: int = 1200) -> str:
    """Shorten to ``limit`` characters, ending on a sentence boundary when possible."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = cut.rfind(". ")
    return (cut[: end + 1] if end > limit // 2 else cut.rstrip()) + " …"


def _language(text: str) -> str:
    words = re.findall(r"[a-z]+", _normalize(text))
    fr = sum(w in FR_MARKERS for w in words)
    en = sum(w in EN_MARKERS for w in words)
    return "fr" if fr > en else "en"


@dataclass(frozen=True)
class Chunk:
    document: str
    section: str
    text: str
    terms: frozenset[str]
    language: str


class RagService:
    def __init__(self, docs_dir: Path | None = None) -> None:
        backend_dir = Path(__file__).resolve().parents[2]
        self.docs_dirs = (
            [docs_dir]
            if docs_dir is not None
            else [backend_dir.parent / "data" / "docs", backend_dir.parent / "documentation"]
        )
        self._index_cache_path = (
            backend_dir.parent / ".rag-index.json" if docs_dir is None else None
        )
        self.api_key = os.getenv("GROQ_API_KEY") or None
        self.model_name = os.getenv("MODEL_NAME", "openai/gpt-oss-20b")
        self._cache_key: tuple[tuple[str, int, int], ...] | None = None
        self._chunks: list[Chunk] = []

    # ------------------------------------------------------------ documents
    def read_document(self, path: Path) -> list[tuple[str, str]]:
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                if reader.is_encrypted and not reader.decrypt(""):
                    logger.warning("Could not read password-protected PDF %s", path.name)
                    return []
                return [
                    (f"Page {page_number}", page.extract_text() or "")
                    for page_number, page in enumerate(reader.pages, start=1)
                ]
            except Exception as exc:  # pragma: no cover - unreadable PDF
                logger.warning("Could not read %s: %s", path.name, exc)
                return []
        if path.suffix.lower() in {".txt", ".md"}:
            return [("Document", path.read_text(encoding="utf-8", errors="ignore"))]
        return []

    def _documents(self) -> list[Path]:
        documents = [
            (len(path.relative_to(docs_dir).parts), path)
            for docs_dir in self.docs_dirs
            if docs_dir.exists()
            for path in docs_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".md", ".txt", ".pdf"}
            and not path.stem.upper().startswith("README")
        ]
        return [
            path
            for _, path in sorted(documents, key=lambda item: (item[0], str(item[1]).casefold()))
        ]

    @staticmethod
    def _document_digest(path: Path) -> bytes:
        digest = hashlib.sha256()
        with path.open("rb") as document:
            for block in iter(lambda: document.read(1024 * 1024), b""):
                digest.update(block)
        return digest.digest()

    def chunks(self) -> list[Chunk]:
        documents = self._documents()
        key = tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in documents)
        if key == self._cache_key:
            return self._chunks
        cached_chunks = self._load_index_cache(key)
        if cached_chunks is not None:
            self._cache_key, self._chunks = key, cached_chunks
            return self._chunks

        chunks: list[Chunk] = []
        seen_documents: set[bytes] = set()
        for path in documents:
            digest = self._document_digest(path)
            if digest in seen_documents:
                continue
            seen_documents.add(digest)
            for section, text in self.read_document(path):
                for block in re.split(r"\n\s*\n", text):
                    block = block.strip()
                    if not block or set(block) <= {"-", " "}:
                        continue
                    lines = block.splitlines()
                    while lines and lines[0].lstrip().startswith("#"):
                        section = lines.pop(0).lstrip("# ").strip()
                    body = "\n".join(lines).strip()
                    if body:
                        chunks.append(
                            Chunk(path.name, section, body, frozenset(_terms(section + " " + body)), _language(body))
                        )
        self._cache_key, self._chunks = key, chunks
        self._save_index_cache(key, chunks)
        return chunks

    def _load_index_cache(self, key: tuple[tuple[str, int, int], ...]) -> list[Chunk] | None:
        if self._index_cache_path is None or not self._index_cache_path.is_file():
            return None
        try:
            payload = json.loads(self._index_cache_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("version") != 1:
                return None
            cached_key = tuple(tuple(item) for item in payload["key"])
            if cached_key != key:
                return None
            return [
                Chunk(
                    document=item["document"],
                    section=item["section"],
                    text=item["text"],
                    terms=frozenset(item["terms"]),
                    language=item["language"],
                )
                for item in payload["chunks"]
            ]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("Could not read RAG index cache %s: %s", self._index_cache_path, exc)
            return None

    def _save_index_cache(self, key: tuple[tuple[str, int, int], ...], chunks: list[Chunk]) -> None:
        if self._index_cache_path is None:
            return
        payload = {
            "version": 1,
            "key": key,
            "chunks": [
                {
                    "document": chunk.document,
                    "section": chunk.section,
                    "text": chunk.text,
                    "terms": sorted(chunk.terms),
                    "language": chunk.language,
                }
                for chunk in chunks
            ],
        }
        try:
            self._index_cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not save RAG index cache %s: %s", self._index_cache_path, exc)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, request: RagRequest, limit: int = 4) -> list[RagSource]:
        """Rank chunks: the question's own words dominate, the attached prediction only steers.

        A generic question ("what should I check first?") is resolved by the predicted
        fault's vocabulary, but an explicit topic ("bearing wear") wins over the context.
        """
        question = _terms(request.question)
        prediction = request.active_prediction
        context = set(CLASS_TERMS.get(prediction.predicted_class, [])) if prediction is not None else set()
        if not question and not context:
            return []
        scored: list[tuple[float, Chunk]] = []
        for chunk in self.chunks():
            q_hits = len(question & chunk.terms)
            c_hits = len(context & chunk.terms)
            if q_hits == 0 and c_hits == 0:
                continue
            score = q_hits / max(len(question), 1) + CONTEXT_WEIGHT * c_hits / max(len(context), 1)
            if chunk.language == request.language:
                score *= 1.25
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        best = scored[0][0] if scored else 1.0
        return [
            RagSource(document=c.document, section=c.section, excerpt=_excerpt(c.text), score=round(min(s / best, 1.0), 3))
            for s, c in scored[:limit]
        ]

    # ------------------------------------------------------------ answers
    def _prediction_summary(self, request: RagRequest) -> str:
        prediction = request.active_prediction
        if prediction is None:
            return "No prediction attached."
        top = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
        parts = [
            f"Predicted condition: {prediction.predicted_class} (confidence {prediction.confidence:.1%})",
            "Top probabilities: " + ", ".join(f"{k} {v:.1%}" for k, v in top),
            "Flagged sensor inputs: " + (", ".join(prediction.anomalous_features) or "none"),
        ]
        if prediction.warnings:
            parts.append("Model warnings: " + " | ".join(prediction.warnings))
        return "\n".join(parts)

    def _offline_answer(self, request: RagRequest, sources: list[RagSource], reason: str) -> str:
        fr = request.language == "fr"
        prediction = request.active_prediction
        names = CLASS_NAMES["fr" if fr else "en"]
        if prediction is not None:
            state = f"**{names.get(prediction.predicted_class, prediction.predicted_class)}** ({prediction.confidence:.1%})"
            flagged = ", ".join(f"`{f}`" for f in prediction.anomalous_features) or ("aucun" if fr else "none")
        else:
            state = "non évalué" if fr else "not evaluated"
            flagged = "-"
        lines = [
            "### Évaluation technique" if fr else "### Technical assessment",
            (f"État du moteur : {state}. Paramètres signalés : {flagged}." if fr
             else f"Motor condition: {state}. Flagged inputs: {flagged}."),
            "",
        ]
        if sources:
            best = sources[0]
            lines += [
                (f"**Extrait le plus pertinent** — {best.document}, « {best.section} » :" if fr
                 else f"**Most relevant guidance** — {best.document}, “{best.section}”:"),
                "",
                *[f"> {line}" for line in best.excerpt.splitlines()],
                "",
            ]
        else:
            lines += [
                ("Aucun document pertinent trouvé dans `data/docs`. Consignez le moteur avant toute "
                 "inspection et comparez courant, température et vibrations aux limites du fabricant." if fr
                 else "No relevant document found in `data/docs`. Isolate the motor before any inspection and "
                 "compare current, temperature and vibration with the manufacturer limits."),
                "",
            ]
        lines.append(f"**Mode hors ligne** — {reason}" if fr else f"**Offline mode** — {reason}")
        return "\n".join(lines)

    def query(self, request: RagRequest) -> RagResponse:
        sources = self.retrieve(request)
        fr = request.language == "fr"
        if not self.api_key:
            reason = ("aucune clé GROQ_API_KEY configurée : réponse construite à partir des documents locaux."
                      if fr else "no GROQ_API_KEY configured: answer built from the local documents.")
            return RagResponse(answer=self._offline_answer(request, sources, reason), sources=sources)

        context = "\n\n".join(f"[{s.document} — {s.section}]\n{s.excerpt}" for s in sources)
        system = (
            "You are an industrial motor maintenance assistant. "
            f"Answer in {'French' if fr else 'English'}, in concise Markdown. "
            "Ground the answer in the context documents and cite them as [document — section]. "
            "If the context is insufficient, say so and give only generic, safe guidance. "
            "Always remind the operator to isolate the motor before any physical inspection.\n\n"
            f"Diagnosis model output:\n{self._prediction_summary(request)}\n\n"
            f"Context documents:\n{context or 'No local documents matched the question.'}"
        )
        history = [{"role": m.role, "content": m.content} for m in request.history[-8:]]
        try:
            from groq import Groq

            result = Groq(api_key=self.api_key, timeout=25.0).chat.completions.create(
                model=self.model_name,
                messages=[{"role": "system", "content": system}, *history, {"role": "user", "content": request.question}],
                temperature=0.2,
            )
            answer = result.choices[0].message.content
            if not answer:
                raise RuntimeError("empty completion")
            return RagResponse(answer=answer, sources=sources)
        except Exception as exc:  # network, quota, invalid key...
            logger.warning("Groq request failed, falling back to offline mode: %s", exc)
            reason = (f"le service LLM n'a pas répondu ({type(exc).__name__}) : réponse construite à partir des documents locaux."
                      if fr else f"the LLM service failed ({type(exc).__name__}): answer built from the local documents.")
            return RagResponse(answer=self._offline_answer(request, sources, reason), sources=sources)
