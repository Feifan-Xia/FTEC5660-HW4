"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

LEGAL_SUFFIXES_LOCAL = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}
_KNOWN_COMPANIES: set[str] = set()
_KNOWN_COMPANY_KEYS: set[str] = set()
_BROKER_KEYS: set[str] = set()
_COMPANY_DOCS: dict[str, list[tuple[str, int]]] = {}
ABLATION_VARIANT = os.environ.get("HW4_VARIANT", "final").strip().lower()
LOCAL_PROVIDER = os.environ.get("HW4_LOCAL_PROVIDER", "").strip().lower()

if LOCAL_PROVIDER == "opencode-go":
    # OpenCode Go routes OpenAI-compatible requests by conversation session.
    session = os.environ.get("OPENCODE_SESSION") or str(uuid.uuid4())
    if not getattr(ChatDeepSeek, "_hw4_opencode_patched", False):
        _original_chat_init = ChatDeepSeek.__init__

        def _opencode_chat_init(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("default_headers", {"x-opencode-session": session})
            if kwargs.get("model") == "deepseek-v4-flash":
                kwargs["model"] = "deepseek-v4.1-flash"
            _original_chat_init(self, *args, **kwargs)

        ChatDeepSeek.__init__ = _opencode_chat_init
        ChatDeepSeek._hw4_opencode_patched = True

PARSE_COMPANIES_PROMPT = """Extract the companies that the question asks about.

Return strict JSON: {"companies": ["name 1", "name 2"]}

Rules:
- Copy each company name exactly as written in the question.
- Include every company in a comparison.
- Exclude brokers, audit firms, auditors, and generic words such as management.
- Return an empty list if the question names no company.

Question: {question}"""

RERANK_PROMPT = """Question: {question}

Candidate passages:
{passages}

Decide whether the passages explicitly contain the requested fact or facts for the
company and fiscal year in the question. Return strict JSON:
{{"answerable": true, "indices": [1, 2]}}

Rules:
- Choose at most 5 passage numbers. Best passage first.
- For a comparison, choose passages for both companies.
- Set answerable to false and indices to [] when the requested figure, person,
  rating, or other fact is absent from every passage.
- A rounded or unrelated passage does not count as the exact requested fact.

JSON:"""


def _clean_text(text: str) -> str:
    """Collapse whitespace without changing the words or numbers themselves."""
    return re.sub(r"\s+", " ", text or "").strip()


def _name_key(name: Any) -> str:
    """Match company names case- and suffix-insensitively."""
    words = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).split()
    return " ".join(w for w in words if w not in LEGAL_SUFFIXES_LOCAL)


def _strip_legal_suffix(name: str) -> str:
    return re.sub(r"\s+(?:Inc|Corp|Corporation|Ltd|Limited|plc|LLC|Co)\.?$", "", name, flags=re.I).strip()


def _extract_doc_meta(file_name: str, html: str) -> tuple[str, int, str]:
    """Read the company, fiscal year and document type from the document header."""
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()

    h1 = soup.find("h1")
    legal_name = _clean_text(h1.get_text(" ", strip=True)) if h1 else file_name
    page_text = _clean_text(soup.get_text(" ", strip=True))
    title_text = _clean_text(soup.title.get_text(" ", strip=True)) if soup.title else ""
    heading_bits = [title_text]
    for node in soup.find_all(["h1", "h2"], limit=4):
        heading_bits.append(_clean_text(node.get_text(" ", strip=True)))
    for node in soup.find_all("p", limit=3):
        heading_bits.append(_clean_text(node.get_text(" ", strip=True)))
    header_text = " ".join(bit for bit in heading_bits if bit)
    lower = header_text.lower()

    if "earnings conference call" in lower or "earnings call" in lower:
        doc_type = "earnings_call"
    elif "results review" in lower:
        doc_type = "research_report"
    elif "annual report" in lower:
        doc_type = "annual_report"
    else:
        doc_type = "annual_report"

    if doc_type == "annual_report":
        match = re.search(r"Annual Report\s+(20\d{2})", header_text, re.I)
    elif doc_type == "earnings_call":
        match = re.search(r"(?:Full Year|FY)\s*(20\d{2}).*Earnings Conference Call", header_text, re.I)
        match = match or re.search(r"\b(20\d{2})\b", header_text)
    else:
        match = re.search(r"FY\s*(20\d{2}).*results review", header_text, re.I)
        match = match or re.search(r"\b(20\d{2})\b", header_text)
    fiscal_year = int(match.group(1)) if match else 2025

    company = _strip_legal_suffix(legal_name.split("(")[0].strip())
    if doc_type == "research_report":
        broker = re.search(r"^\s*(.+?)\s+[—-]\s+Equity Research", page_text, re.I)
        if broker:
            _BROKER_KEYS.add(_name_key(broker.group(1)))
    return company, fiscal_year, doc_type


def _split_long_text(text: str, limit: int) -> list[str]:
    """Keep every word while fitting the text into a chunk."""
    text = _clean_text(text)
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        candidate = " ".join(current + [word])
        if len(candidate) <= limit:
            current.append(word)
        else:
            if current:
                pieces.append(" ".join(current))
            current = [word]
    if current:
        pieces.append(" ".join(current))
    return pieces


def _message_text(value: Any) -> str:
    """Read text from a LangChain message or a plain string."""
    if isinstance(value, str):
        return value
    content = getattr(value, "content", value)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def _json_object(text: str) -> dict[str, Any]:
    """Parse one JSON object from a model reply that may use a Markdown fence."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model reply")
    value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("model reply is not a JSON object")
    return value


def _tokenize(text: Any) -> list[str]:
    """Lexical tokens that keep numbers and lightly normalise plurals."""
    text = str(text or "").lower().replace("\u2212", "-")
    text = re.sub(r"\(([\d,.]+)\)", r"-\1", text)
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?|[a-z][a-z'-]*", text)
    tokens: list[str] = []
    for token in found:
        if token[0].isdigit():
            tokens.append(token)
            if "," in token:
                tokens.append(token.replace(",", ""))
            continue
        token = token.strip("'-")
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        if token:
            tokens.append(token)
    return tokens


def _supported_years(doc_type: str, fiscal_year: int) -> set[int]:
    """Years that can appear in a document of this type."""
    if doc_type == "annual_report":
        return {fiscal_year, fiscal_year - 1}
    if doc_type == "earnings_call":
        return {fiscal_year, fiscal_year + 1}
    return {fiscal_year, fiscal_year + 1, fiscal_year + 2}


QUESTION_STOPWORDS = {
    "what", "which", "who", "how", "much", "many", "was", "were", "is", "are",
    "did", "does", "do", "the", "of", "for", "to", "at", "on", "in", "by", "with",
    "and", "or", "its", "it", "company", "companies", "report", "reported",
    "held", "hold", "generate", "generated", "value", "year", "fy", "december",
    "usd", "millions", "million", "percent", "end", "how", "from", "that", "this",
    "their", "our", "has", "have", "had", "about", "announce", "announced",
}


def _content_terms(question: str, companies: list[str]) -> list[str]:
    """Distinctive question words used to boost the matching fact row."""
    company_tokens = set(_tokenize(" ".join(companies)))
    terms: list[str] = []
    for token in _tokenize(question):
        if token in QUESTION_STOPWORDS or token in company_tokens:
            continue
        if len(token) > 3 and not token[0].isdigit() and token not in terms:
            terms.append(token)
    return terms


def _allowed_doc_years(question_year: int, doc_type: str) -> set[int]:
    """Document years that may contain a fact for this question year."""
    if doc_type == "annual_report":
        return {question_year, question_year + 1}
    if doc_type == "earnings_call":
        return {question_year - 1, question_year}
    return {question_year - 2, question_year - 1, question_year}


def _naive_chunks(file_name: str, html: str) -> list[Document]:
    """B0 baseline: BeautifulSoup get_text() with fixed-size splitting."""
    company, fiscal_year, doc_type = _extract_doc_meta(file_name, html)
    _KNOWN_COMPANIES.add(company)
    _KNOWN_COMPANY_KEYS.add(_name_key(company))
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()
    text = _clean_text(soup.get_text(" ", strip=True))
    chunks = []
    for piece in _split_long_text(text, 1200):
        chunks.append(Document(
            page_content=piece,
            metadata={"source": file_name, "company": company,
                      "fiscal_year": fiscal_year, "doc_type": doc_type,
                      "section": "", "kind": "text"},
        ))
    return chunks


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE
    soup = BeautifulSoup(table_html or "", "lxml")
    table = soup.find("table") or soup
    caption_node = table.find("caption")
    caption = _clean_text(caption_node.get_text(" ", strip=True)) if caption_node else ""

    header_cells: list[str] = []
    thead = table.find("thead")
    header_rows = thead.find_all("tr") if thead else []
    if not header_rows:
        first_row = table.find("tr")
        header_rows = [first_row] if first_row else []
    for row in header_rows:
        cells = row.find_all(["th", "td"], recursive=False)
        if cells:
            header_cells = [_clean_text(c.get_text(" ", strip=True)) for c in cells]

    lines: list[str] = []
    for row in table.find_all("tr"):
        if thead and row.find_parent("thead") is not None:
            continue
        cells = row.find_all(["th", "td"], recursive=False)
        if len(cells) < 2:
            continue
        values = [_clean_text(c.get_text(" ", strip=True)) for c in cells]
        row_label = values[0]
        if not row_label:
            continue
        columns = header_cells[1:]
        if len(columns) != len(values) - 1:
            columns = [f"column {i + 1}" for i in range(len(values) - 1)]

        full_line = f"{row_label} | " + " | ".join(
            f"{col}: {value}" for col, value in zip(columns, values[1:]) if value
        )
        if len(full_line) <= MAX_LINE_CHARS:
            lines.append(full_line)
        else:
            for col, value in zip(columns, values[1:]):
                if value:
                    piece = f"{row_label} | {col}: {value}"
                    if len(piece) <= MAX_LINE_CHARS:
                        lines.append(piece)
    return (caption + "\n" if caption else "") + "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    ### YOUR CODE HERE
    if ABLATION_VARIANT == "b0":
        return _naive_chunks(file_name, html)
    company, fiscal_year, doc_type = _extract_doc_meta(file_name, html)
    _KNOWN_COMPANIES.add(company)
    _KNOWN_COMPANY_KEYS.add(_name_key(company))
    _COMPANY_DOCS.setdefault(_name_key(company), []).append((doc_type, fiscal_year))

    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()
    root = soup.body or soup

    blocks: list[tuple[str, str, str]] = []
    section = "Document overview"
    for node in root.find_all(["h1", "h2", "h3", "p", "li", "table"]):
        if node.name in ("h2", "h3"):
            section = _clean_text(node.get_text(" ", strip=True)) or section
            continue
        if node.name != "table" and node.find_parent("table") is not None:
            continue
        if node.name == "table":
            table_lines = table_to_text(str(node)).splitlines()
            caption = table_lines[0] if table_lines else ""
            for line in table_lines[1:]:
                blocks.append((f"{caption}\n{line}" if caption else line, section, "table"))
        else:
            text = _clean_text(node.get_text(" ", strip=True))
            if text:
                blocks.append((text, section, "text"))
    if not blocks:
        blocks.append((_clean_text(root.get_text(" ", strip=True)), section, "text"))

    chunks: list[Document] = []
    current: list[str] = []
    current_section = ""
    current_kind = "text"

    def flush() -> None:
        nonlocal current, current_section, current_kind
        if not current:
            return
        header = (
            f"source: {file_name} | company: {company} | "
            f"fiscal_year: {fiscal_year} | doc_type: {doc_type}"
        )
        body = f"Section: {current_section}\n" + "\n\n".join(current)
        chunks.append(Document(
            page_content=f"{header}\n{body}",
            metadata={
                "source": file_name,
                "company": company,
                "fiscal_year": fiscal_year,
                "doc_type": doc_type,
                "section": current_section,
                "kind": current_kind,
            },
        ))
        current, current_section, current_kind = [], "", "text"

    for text, block_section, block_kind in blocks:
        header = (
            f"source: {file_name} | company: {company} | "
            f"fiscal_year: {fiscal_year} | doc_type: {doc_type}"
        )
        budget = MAX_CHUNK_CHARS - len(header) - len(f"Section: {block_section}\n") - 4
        for piece in _split_long_text(text, max(200, budget)):
            candidate = "\n\n".join(current + [piece])
            candidate_budget = MAX_CHUNK_CHARS - len(header) - len(f"Section: {block_section}\n") - 4
            if current and (block_section != current_section or len(candidate) > candidate_budget):
                flush()
                candidate_budget = MAX_CHUNK_CHARS - len(header) - len(f"Section: {block_section}\n") - 4
            current.append(piece)
            current_section = block_section
            if block_kind == "table":
                current_kind = "table"
    flush()
    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE
    def question_year() -> int | None:
        patterns = [
            r"\bFY\s*(20\d{2})\b",
            r"\bfiscal\s+year\s*(20\d{2})\b",
            r"\b31\s+December\s+(20\d{2})\b",
            r"\bDecember\s+(20\d{2})\b",
        ]
        hits: list[tuple[int, int]] = []
        for pattern in patterns:
            for match in re.finditer(pattern, question, re.I):
                hits.append((match.start(), int(match.group(1))))
        return min(hits)[1] if hits else None

    lower = question.lower()
    if "earnings call" in lower or "fourth-quarter" in lower:
        doc_type = "earnings_call"
    elif re.search(
        r"\b(?:target price|investment rating|rating|forecast|results review|"
        r"equity research|broker|estimates)\b",
        lower,
    ):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    def clean_names(names: Any) -> list[str]:
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, (list, tuple)):
            return []
        output: list[str] = []
        seen: set[str] = set()
        for raw in names:
            name = _clean_text(str(raw)).strip(" .,;:")
            name = re.sub(r"['\u2019]s$", "", name, flags=re.I)
            name = _strip_legal_suffix(name)
            key = _name_key(name)
            if not key or key in seen or key in _BROKER_KEYS:
                continue
            if re.search(r"\b(?:LLP|Securities|Equity Research|Capital)\b", name, re.I):
                continue
            seen.add(key)
            output.append(name)
        return output

    def known_matches() -> list[str]:
        hits: list[tuple[int, str]] = []
        for name in sorted(_KNOWN_COMPANIES, key=len, reverse=True):
            suffix = r"(?:\s+(?:Inc|Corp|Corporation|Ltd|Limited|plc|LLC|Co)\.?)?"
            pattern = rf"(?<!\w){re.escape(name)}{suffix}(?:['\u2019]s)?(?!\w)"
            for match in re.finditer(pattern, question, re.I):
                hits.append((match.start(), name))
        hits.sort()
        return clean_names([name for _, name in hits])

    try:
        reply = make_llm(temperature=0.0, max_tokens=180).invoke(
            PARSE_COMPANIES_PROMPT.format(question=question)
        )
        companies = clean_names(_json_object(_message_text(reply)).get("companies", []))
    except Exception:
        companies = []
    for name in known_matches():
        if _name_key(name) not in {_name_key(c) for c in companies}:
            companies.append(name)
    if not companies:
        tail = question.split(":", 1)[-1] if ":" in question else question
        candidates = re.findall(r"\b(?:[A-Z][\w'&-]*\s+){1,4}[A-Z][\w'&-]*\b", tail)
        companies = clean_names(candidates)[:2]

    return {
        "companies": companies,
        "fiscal_year": question_year(),
        "doc_type": doc_type,
    }


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ### YOUR CODE HERE
    from rank_bm25 import BM25Okapi

    docs = list(chunks)
    doc_keys: list[str] = []
    doc_types: list[str] = []
    doc_years: list[int | None] = []
    searchable: list[str] = []
    company_keys: set[str] = set()
    for doc in docs:
        meta = doc.metadata or {}
        key = _name_key(meta.get("company", ""))
        doc_keys.append(key)
        doc_types.append(str(meta.get("doc_type", "annual_report")))
        doc_years.append(meta.get("fiscal_year") if isinstance(meta.get("fiscal_year"), int) else None)
        company_keys.add(key)
        searchable.append(
            doc.page_content + "\n" + " ".join([
                str(meta.get("company", "")), str(meta.get("company", "")),
                str(meta.get("doc_type", "")), str(meta.get("fiscal_year", "")),
                str(meta.get("section", "")),
            ])
        )
    tokenized = [_tokenize(text) for text in searchable]
    return {
        "docs": docs,
        "doc_keys": doc_keys,
        "doc_types": doc_types,
        "doc_years": doc_years,
        "company_keys": company_keys,
        "bm25": BM25Okapi(tokenized),
    }


def _plain_retrieve(index: Any, question: str) -> list[Document]:
    """B0/V1: BM25 top-5 over the whole corpus, with no query logic."""
    docs = index["docs"]
    scores = index["bm25"].get_scores(_tokenize(question))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked[:MAX_RETRIEVED]]


def _rerank_candidates(index: Any, question: str, candidates: list[int]) -> list[Document]:
    """Use the same allowed LLM to check answerability and choose the best passages."""
    docs = index["docs"]
    if not candidates:
        return []
    passages = []
    for number, position in enumerate(candidates[:12], 1):
        passages.append(f"[{number}] {docs[position].page_content[:1500]}")
    try:
        reply = make_llm(temperature=0.0, max_tokens=200).invoke(
            RERANK_PROMPT.format(question=question, passages="\n\n".join(passages))
        )
        parsed = _json_object(_message_text(reply))
    except Exception:
        return [docs[i] for i in candidates[:MAX_RETRIEVED]]
    if parsed.get("answerable") is False:
        return []
    chosen: list[int] = []
    raw_indices = parsed.get("indices", [])
    if not isinstance(raw_indices, (list, tuple)):
        raw_indices = []
    for value in raw_indices:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= len(candidates) and candidates[number - 1] not in chosen:
            chosen.append(candidates[number - 1])
    if not chosen:
        chosen = candidates[:MAX_RETRIEVED]
    return [docs[i] for i in chosen[:MAX_RETRIEVED]]


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    ### YOUR CODE HERE
    if ABLATION_VARIANT in ("b0", "v1"):
        return _plain_retrieve(index, question)

    docs = index["docs"]
    parsed = parse_query(question)
    companies = parsed.get("companies", []) if isinstance(parsed, dict) else []
    doc_type = parsed.get("doc_type", "annual_report") if isinstance(parsed, dict) else "annual_report"
    year = parsed.get("fiscal_year") if isinstance(parsed, dict) else None
    keys = [_name_key(c) for c in companies if _name_key(c)]
    key_set = set(keys)

    if any(key not in index["company_keys"] for key in keys):
        return []
    if year is not None:
        supported = set()
        for dtype, fyear in zip(index["doc_types"], index["doc_years"]):
            if dtype == doc_type and isinstance(fyear, int):
                supported.update(_supported_years(dtype, fyear))
        if year not in supported:
            return []

    allowed_doc_years = _allowed_doc_years(year, doc_type) if year is not None else None
    pool: list[int] = []
    for i, doc in enumerate(docs):
        if keys and index["doc_keys"][i] not in key_set:
            continue
        if index["doc_types"][i] != doc_type:
            continue
        if allowed_doc_years is not None and index["doc_years"][i] not in allowed_doc_years:
            continue
        pool.append(i)
    if not pool:
        return []

    query_tokens = _tokenize(question + " " + " ".join(companies))
    raw_scores = index["bm25"].get_scores(query_tokens)
    content_terms = _content_terms(question, companies)
    low = min(raw_scores[i] for i in pool)
    high = max(raw_scores[i] for i in pool)
    numeric_question = bool(re.search(
        r"how much|what was|what were|value|at 31 december|in usd|in percent|revenues?|income|assets|cash|employees|borrowing|receivable|inventor",
        question, re.I,
    ))
    scores: dict[int, float] = {}
    for i in pool:
        score = (raw_scores[i] - low) / (high - low + 1e-9)
        text = docs[i].page_content
        text_tokens = set(_tokenize(text))
        score += min(0.50, 0.12 * sum(term in text_tokens for term in content_terms))
        if year is not None and str(year) in text:
            score += 0.20
        if numeric_question and (docs[i].metadata or {}).get("kind") == "table":
            score += 0.12
        scores[i] = score

    if len(keys) > 1 and ABLATION_VARIANT in ("v3", "final"):
        per_company: dict[str, list[int]] = {}
        for key in keys:
            company_pool = [i for i in pool if index["doc_keys"][i] == key]
            per_company[key] = sorted(company_pool, key=lambda i: scores[i], reverse=True)[:6]
        candidates: list[int] = []
        for rank in range(6):
            for key in keys:
                if rank < len(per_company[key]) and per_company[key][rank] not in candidates:
                    candidates.append(per_company[key][rank])
    else:
        candidates = sorted(pool, key=lambda i: scores[i], reverse=True)[:12]

    if ABLATION_VARIANT == "final":
        return _rerank_candidates(index, question, candidates)
    return [docs[i] for i in candidates[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
