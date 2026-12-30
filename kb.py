"""
Core logic for the PDF Knowledge Assistant (no UI code in this file).

Pipeline
    PDF bytes -> text per page -> overlapping chunks (with page numbers)
    -> TF-IDF index
    question -> top-k chunks -> support check -> answer
              -> Gemini (if an API key is set), grounded on the retrieved chunks
              -> extractive fallback (no key needed): best-matching sentences, cited

Questions the documents do not cover are refused before any LLM call when the
retrieval score is too low, and the LLM is also instructed to answer NOT_FOUND.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from io import BytesIO

from langchain_text_splitters import RecursiveCharacterTextSplitter
from nltk.stem import PorterStemmer
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK_SIZE = 600          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
TOP_K = 4                 # passages passed to the answer step
# Support gate: the share of the question's content terms that must appear in the
# retrieved passages. Below this, the document is treated as not covering the question.
MIN_COVERAGE = 0.5
# Words common to almost every policy document. They say nothing about the topic.
DOMAIN_STOP_WORDS = {
    "company", "policy", "employee", "new", "get", "need", "often",
    "today", "like", "tell", "know", "want",
}
_STEMMER = PorterStemmer()

DEFAULT_MODEL = "gemini-2.5-flash"
NOT_FOUND_TOKEN = "NOT_FOUND"
UNSUPPORTED_MESSAGE = (
    "I couldn't find an answer to that in the uploaded documents, so I won't guess. "
    "Try rephrasing the question, or check with the policy owner directly."
)

PROMPT_TEMPLATE = """You are a document assistant for employees.
Answer the question using ONLY the numbered context passages below.
- Cite the passages you relied on, for example [1] or [2][3].
- Be concise. State the specific figures, limits and conditions from the text.
- If the context does not contain the answer, reply with exactly: NOT_FOUND
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:"""


class DocumentError(ValueError):
    """Raised when a document cannot be read or indexed."""


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str   # file name the chunk came from
    page: int     # 1-based page number


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity to the question, 0..1


@dataclass
class Answer:
    question: str
    text: str
    supported: bool
    mode: str                                  # "gemini" or "extractive"
    sources: list[Hit] = field(default_factory=list)
    note: str = ""                             # e.g. an LLM error that triggered the fallback


# ---------------------------------------------------------------- ingestion

def load_pdf(data: bytes | str, source_name: str) -> list[Chunk]:
    """Extract text page by page from a PDF (bytes or file path) and split it into chunks."""
    reader = PdfReader(BytesIO(data) if isinstance(data, bytes) else data)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        # Section headings have no closing punctuation; add it so a heading becomes its own sentence.
        raw = re.sub(r"(?m)^(Section \d+:[^\n.!?]*)$", r"\1.", raw)
        # PDFs wrap lines visually; join them so sentences are not cut mid-thought.
        text = re.sub(r"\s*\n\s*", " ", raw)
        text = re.sub(r" {2,}", " ", text).strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            chunks.append(Chunk(piece, source_name, page_no))
    if not chunks:
        raise DocumentError(
            f"No extractable text in '{source_name}'. It may be a scanned image; run OCR first."
        )
    return chunks


# ---------------------------------------------------------------- retrieval

class KnowledgeBase:
    """TF-IDF index over chunks. Lexical retrieval: fast, offline, no API key needed."""

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise DocumentError("Nothing to index.")
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            tokenizer=content_terms_list,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, question: str, k: int = TOP_K) -> list[Hit]:
        query = self._vectorizer.transform([question])
        sims = cosine_similarity(query, self._matrix).ravel()
        best = sims.argsort()[::-1][:k]
        return [Hit(self.chunks[i], float(sims[i])) for i in best if sims[i] > 0]


# ---------------------------------------------------------------- answering

def answer_question(
    kb: KnowledgeBase,
    question: str,
    api_key: str | None = None,
    model: str | None = None,
) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")

    hits = kb.search(question)
    if _coverage(question, hits) < MIN_COVERAGE:
        return _unsupported(question, hits)

    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            text = _llm_answer(question, hits, api_key, model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
        except Exception as exc:  # network, quota, bad key, etc. -> degrade gracefully
            fallback = _extractive_answer(question, hits)
            if fallback is None:
                return _unsupported(question, hits, note=f"LLM error: {exc}")
            return Answer(question, fallback, True, "extractive", hits, note=f"LLM error: {exc}")
        if text.startswith(NOT_FOUND_TOKEN) or not text:
            return _unsupported(question, hits)
        return Answer(question, text, True, "gemini", hits)

    text = _extractive_answer(question, hits)
    if text is None:
        return _unsupported(question, hits)
    return Answer(question, text, True, "extractive", hits)


def _unsupported(question: str, hits: list[Hit], note: str = "") -> Answer:
    text = UNSUPPORTED_MESSAGE
    if hits:
        closest = hits[0].chunk
        text += (
            f" The closest section I found is in {closest.source}, page {closest.page}, "
            "but it does not answer this question."
        )
    return Answer(question, text, False, "extractive", hits, note=note)


def _llm_answer(question: str, hits: list[Hit], api_key: str, model: str) -> str:
    from google import genai  # imported lazily so extractive mode works without the SDK

    context = "\n\n".join(
        f"[{i}] ({h.chunk.source}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=PROMPT_TEMPLATE.format(context=context, question=question),
    )
    return (response.text or "").strip()


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|\s+(?=Section \d+:)")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip()) > 20]


def content_terms_list(text: str) -> list[str]:
    """Lowercase, drop stop words, and stem: 'Passwords' and 'password' both become 'password'."""
    terms = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 2 and word not in ENGLISH_STOP_WORDS and word not in DOMAIN_STOP_WORDS:
            terms.append(_STEMMER.stem(word))
    return terms


def _terms(text: str) -> set[str]:
    return set(content_terms_list(text))


def _coverage(question: str, hits: list[Hit]) -> float:
    """Share of the question's content terms that appear somewhere in the retrieved passages."""
    q_terms = _terms(question)
    if not q_terms or not hits:
        return 0.0
    doc_terms = set().union(*(_terms(h.chunk.text) for h in hits))
    return len(q_terms & doc_terms) / len(q_terms)


def _extractive_answer(question: str, hits: list[Hit], max_sentences: int = 2) -> str | None:
    """No-LLM fallback: return the sentences that share the most terms with the question."""
    q_terms = _terms(question)
    scored: list[tuple[int, int, str, int]] = []
    for rank, hit in enumerate(hits, start=1):
        for sentence in _sentences(hit.chunk.text):
            overlap = len(q_terms & _terms(sentence))
            if overlap:
                scored.append((overlap, -rank, sentence, rank))
    if not scored:
        return None
    scored.sort(reverse=True)

    chosen: list[tuple[str, int]] = []
    for overlap, _, sentence, rank in scored:
        # Chunks overlap, so the same sentence can show up twice; skip near-duplicates.
        if any(sentence in s or s in sentence for s, _ in chosen):
            continue
        # Extra sentences must share at least two terms with the question (scored is sorted).
        if chosen and overlap < 2:
            break
        chosen.append((sentence, rank))
        if len(chosen) == max_sentences:
            break
    return "From the document: " + " ".join(f"{s} [{r}]" for s, r in chosen)
