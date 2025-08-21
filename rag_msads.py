# rag_msads.py
# Backend helpers for the MSADS RAG app

from __future__ import annotations

import os
import re
import requests
from typing import List, Dict, Tuple

from bs4 import BeautifulSoup
from urllib.parse import urljoin

# --- LangChain / friends (version-safe imports) ---
try:
    # LC 0.3 style
    from langchain_core.retrievers import BaseRetriever as LCBaseRetriever
except Exception:  # pragma: no cover
    from langchain.schema import BaseRetriever as LCBaseRetriever  # LC <= 0.2

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain.docstore.document import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Pydantic v2 / v1 compatibility
try:
    from pydantic import Field, ConfigDict
    _P2 = True
except Exception:  # pragma: no cover
    from pydantic import Field
    _P2 = False

from dotenv import load_dotenv

# ---------------------------------------------------------------------
# Config / URLs
# ---------------------------------------------------------------------
HEADERS = {"User-Agent": "Mozilla/5.0"}

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

BASE = "https://datascience.uchicago.edu/education/masters-programs/ms-in-applied-data-science/"
COURSE_PROGRESSIONS_URL = urljoin(BASE, "course-progressions/")
ONLINE_URL   = urljoin(BASE, "online-program/")
INPERSON_URL = urljoin(BASE, "in-person-program/")
CAPSTONE_URL = urljoin(BASE, "capstone-projects/")
FAQ_URL      = urljoin(BASE, "faqs/")
APPLY_URL    = urljoin(BASE, "how-to-apply/")
EVENTS_URL   = urljoin(BASE, "events-deadlines/")

TUITION_URL  = "https://datascience.uchicago.edu/education/tuition-fees-aid/"

MARKETING_URLS = [
    ONLINE_URL,
    INPERSON_URL,
    CAPSTONE_URL,
    FAQ_URL,
    APPLY_URL,
    EVENTS_URL,
    TUITION_URL,
]

PERSIST_DIR = "chroma_msads_unified"

# ---------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------
CURRENCY_RE = r"\$[\d,]+(?:\.\d+)?(?:\+)?"

def get_html(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text

def clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

def collect_until_next_heading(h) -> List[object]:
    nodes = []
    for sib in h.next_siblings:
        nm = getattr(sib, "name", None)
        if nm in ["h2", "h3"]:
            break
        nodes.append(sib)
    return nodes

# ---------------------------------------------------------------------
# Query hinting & wrapper retriever
# ---------------------------------------------------------------------
def detect_category_hints(q: str) -> List[str]:
    ql = (q or "").lower()
    cats = []
    if re.search(r"\bcore\b", ql): cats.append("core")
    if re.search(r"\bfound(ation|ational)\b", ql): cats.append("foundational")
    if re.search(r"\belectives?\b", ql): cats.append("elective")
    if re.search(r"\bcapstone|thesis\b", ql): cats.append("capstone")
    if re.search(r"\bcareer\b", ql): cats.append("career")
    if re.search(r"\btuition|fees|aid|scholarship\b", ql): cats.append("tuition")
    if re.search(r"\bdeadline|event|info session|immersion\b", ql): cats.append("deadlines")
    if re.search(r"\bapply|application|requirements|portfolio\b", ql): cats.append("admissions")
    return cats

class PrefixedQueryRetriever(LCBaseRetriever):
    base: LCBaseRetriever = Field(...)

    # Pydantic config (v2 / v1)
    if _P2:
        model_config = ConfigDict(arbitrary_types_allowed=True)
    else:  # pragma: no cover
        class Config:
            arbitrary_types_allowed = True

    def _augment(self, query: str) -> str:
        cats = detect_category_hints(query)
        if not cats:
            return query
        order = ["core","foundational","elective","capstone","career","tuition","deadlines","admissions"]
        cats = [c for c in order if c in cats]
        hint = cats[0]
        return (f"{hint.title()} Courses — {query}"
                if hint in {"core","foundational","elective"}
                else f"{hint.title()} — {query}")

    def _get_relevant_documents(self, query: str) -> List[Document]:
        q2 = self._augment(query)
        try:
            return self.base.get_relevant_documents(q2)
        except Exception:
            return self.base.invoke(q2)

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        q2 = self._augment(query)
        try:
            return await self.base.aget_relevant_documents(q2)
        except Exception:
            return await self.base.ainvoke(q2)

# ---------------------------------------------------------------------
# Parsers (course progressions, tuition, application, general)
# ---------------------------------------------------------------------
def extract_from_progressions(html: str) -> Dict[str, List[str] | str]:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n", strip=True)

    found_pattern = re.compile(r"^\s*([A-Za-z].*?)\s+\(Foundational\)\s+Optional", re.MULTILINE)
    foundational = dedupe_preserve_order([clean(m) for m in found_pattern.findall(text)])

    core_titles: List[str] = []
    core_section_nodes: List[object] = []
    for h in soup.find_all(["h2", "h3"]):
        ht = clean(h.get_text(" ", strip=True)).lower()
        if "core" in ht:
            core_section_nodes.extend(collect_until_next_heading(h))

    if core_section_nodes:
        box = BeautifulSoup("<div></div>", "html.parser")
        for n in core_section_nodes:
            box.div.append(n if hasattr(n, "name") else soup.new_string(str(n)))
        for a in box.select("a"):
            t = clean(a.get_text(" ", strip=True))
            if t: core_titles.append(t)
        for li in box.select("ul li, ol li"):
            t = clean(li.get_text(" ", strip=True))
            if t: core_titles.append(t)

    letter_grade_matches = [clean(m) for m in re.findall(r"^\s*([A-Za-z].*?)\s+Letter Grade", text, flags=re.MULTILINE)]
    expanded: List[str] = []
    for t in letter_grade_matches:
        if " or " in t:
            left, right = [p.strip() for p in t.split(" or ", 1)]
            expanded.extend([left, right])
        else:
            expanded.append(t)

    deny_substrings = ("Elective","Capstone","Career Seminar","Independent Study","Thesis","Internship","Practicum")
    expanded = [t for t in expanded if not any(ds.lower() in t.lower() for ds in deny_substrings)]

    merged = dedupe_preserve_order(core_titles + expanded)
    merged = [t for t in merged if not re.match(r"core\b", t.lower()) and len(t) > 3]
    core = merged

    electives = []
    m = re.search(r"Past electives include:\s*(.+?)\.", text)
    if m:
        blob = m.group(1)
        parts = []
        for chunk in blob.split(","):
            parts.extend(re.split(r"\s+and\s+", chunk))
        electives = dedupe_preserve_order([clean(p) for p in parts if clean(p)])

    career_desc = ""
    idx = text.find("Career Seminar (Required)")
    if idx != -1:
        window = text[idx: idx + 1200]
        sentences = re.split(r"(?<=[.!?])\s+", window)
        career_desc = clean(" ".join(sentences[:5]))

    return {"foundational": foundational, "core": core, "electives_sample": electives, "career": career_desc}

def extract_tuition(html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    lines: List[str] = []

    for tag in soup.select("p, li"):
        t = clean(tag.get_text(" ", strip=True))
        if t and (re.search(CURRENCY_RE, t) or any(k in t.lower() for k in
            ["per course", "per-credit", "deposit", "scholarship", "aid", "loans", "billing"])):
            lines.append(t)

    for table in soup.select("table"):
        for tr in table.select("tr"):
            row_txt = " | ".join(clean(td.get_text(" ", strip=True)) for td in tr.select("th, td"))
            if re.search(CURRENCY_RE, row_txt) or "per course" in row_txt.lower():
                lines.append(row_txt)

    lines = dedupe_preserve_order([l for l in lines if len(l) >= 6])
    return list(lines)

def extract_apply(html: str, url: str) -> List[Document]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(['script','style','header','footer','nav']):
        tag.decompose()

    req_lines, dl_lines = [], []

    def _harvest(nodes) -> List[str]:
        box = BeautifulSoup("<div></div>", "html.parser")
        for n in nodes:
            box.div.append(n if hasattr(n, "name") else soup.new_string(str(n)))
        out = []
        for a in box.select("a"):
            t = clean(a.get_text(" ", strip=True))
            if t and len(t) > 4: out.append(t)
        for li in box.select("ul li, ol li"):
            t = clean(li.get_text(" ", strip=True))
            if t and len(t) > 4: out.append(t)
        for b in box.select("strong,b"):
            t = clean(b.get_text(" ", strip=True))
            if t and 5 <= len(t) <= 180: out.append(t)
        for p in box.select("p"):
            t = clean(p.get_text(" ", strip=True))
            if not t: 
                continue
            lower = t.lower()
            if len(t) <= 260 and any(k in lower for k in [
                "transcript","candidate statement","personal statement","resume","cv",
                "letters of recommendation","recommendation","toefl","ielts","gre",
                "programming","supplement","portfolio","fee","waiver","deadline",
                "application opens","application deadline","priority","international"
            ]):
                out.append(t)
        return dedupe_preserve_order(out)

    for h in soup.find_all(["h2","h3"]):
        title = clean(h.get_text(" ", strip=True)).lower()
        nodes = collect_until_next_heading(h)
        harvested = _harvest(nodes)
        if not harvested:
            continue
        if any(k in title for k in ["apply","application","requirements","portfolio","programming"]):
            req_lines.extend(harvested)
        if any(k in title for k in ["deadline","deadlines","priority","international","dates","timeline"]):
            dl_lines.extend(harvested)

    docs: List[Document] = []
    if req_lines:
        body = "Application Requirements\n" + "\n".join(f"- {x}" for x in dedupe_preserve_order(req_lines))
        docs.append(Document(page_content=body, metadata={"url": url, "category": "admissions", "src": "marketing"}))
    if dl_lines:
        body = "Application Deadlines\n" + "\n".join(f"- {x}" for x in dedupe_preserve_order(dl_lines))
        docs.append(Document(page_content=body, metadata={"url": url, "category": "deadlines", "src": "marketing"}))
    return docs

def label_from_title(title: str) -> str:
    t = title.lower()
    if "foundational" in t: return "foundational"
    if "core" in t: return "core"
    if "elective" in t: return "elective"
    if "capstone" in t: return "capstone"
    if "career" in t or "seminar" in t: return "career"
    if "tuition" in t or "fees" in t or "aid" in t: return "tuition"
    if "apply" in t or "requirements" in t or "portfolio" in t: return "admissions"
    if "deadline" in t or "event" in t or "immersion" in t: return "deadlines"
    if "faq" in t: return "faq"
    return "overview"

def slice_sections(soup: BeautifulSoup) -> List[Tuple[str, List[object]]]:
    out = []
    for h in soup.find_all(["h2", "h3"]):
        title = clean(h.get_text(" ", strip=True))
        if not title:
            continue
        nodes = collect_until_next_heading(h)
        out.append((title, nodes))
    return out

def extract_bullets_from_nodes(nodes: List[object], soup: BeautifulSoup) -> List[str]:
    tmp = BeautifulSoup("<div></div>", "html.parser")
    for n in nodes:
        tmp.div.append(n if hasattr(n, "name") else soup.new_string(str(n)))
    items = []
    for a in tmp.select("a"):
        t = clean(a.get_text(" ", strip=True))
        if t and len(t) > 4: items.append(t)
    for li in tmp.select("ul li, ol li"):
        t = clean(li.get_text(" ", strip=True))
        if t and len(t) > 4: items.append(t)
    for b in tmp.select("strong,b"):
        t = clean(b.get_text(" ", strip=True))
        if t and 5 <= len(t) <= 180: items.append(t)

    PARA_HINTS = [
        "transcript","candidate statement","personal statement","resume","cv",
        "letters of recommendation","recommendation","toefl","ielts","gre",
        "programming","supplement","portfolio","fee","waiver","deadline",
        "application opens","application deadline","priority","international",
        "capstone","seminar","scholarship","aid","loan","billing"
    ]
    for p in tmp.select("p"):
        t = clean(p.get_text(" ", strip=True))
        if not t:
            continue
        low = t.lower()
        if len(t) <= 260 and any(k in low for k in PARA_HINTS):
            items.append(t)

    return dedupe_preserve_order(items)

def parse_marketing_page(url: str) -> List[Document]:
    html = get_html(url)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(['script', 'style', 'header', 'footer', 'nav']):
        tag.decompose()

    docs: List[Document] = []
    norm = url.rstrip("/").lower()
    is_tuition = norm == TUITION_URL.rstrip("/").lower()
    is_apply   = norm == APPLY_URL.rstrip("/").lower()

    if is_tuition:
        titems = extract_tuition(html)
        if titems:
            body = "Tuition & Aid (site-wide)\n" + "\n".join(f"- {x}" for x in titems)
            docs.append(Document(
                page_content=body,
                metadata={"url": url, "category": "tuition", "src": "tuition_page"}
            ))
        return docs

    if is_apply:
        docs.extend(extract_apply(html, url))

    for title, nodes in slice_sections(soup):
        items = extract_bullets_from_nodes(nodes, soup)
        if not items:
            continue
        cat = label_from_title(title)
        body = f"{title}\n" + "\n".join(f"- {it}" for it in items)
        docs.append(Document(page_content=body, metadata={"url": url, "category": cat, "src": "marketing"}))

    return docs

# ---------------------------------------------------------------------
# Build parents / chunk / retriever / QA
# ---------------------------------------------------------------------
def build_parents() -> List[Document]:
    parents: List[Document] = []

    cp_html = get_html(COURSE_PROGRESSIONS_URL)
    payload = extract_from_progressions(cp_html)

    if payload["foundational"]:
        parents.append(Document(
            page_content="Foundational Courses (noncredit, optional)\n" + "\n".join(f"- {c}" for c in payload["foundational"]),
            metadata={"url": COURSE_PROGRESSIONS_URL, "category": "foundational", "src": "course_progressions"}
        ))
    if payload["core"]:
        parents.append(Document(
            page_content="Core Courses\n" + "\n".join(f"- {c}" for c in payload["core"]),
            metadata={"url": COURSE_PROGRESSIONS_URL, "category": "core", "src": "course_progressions"}
        ))
    if payload["electives_sample"]:
        parents.append(Document(
            page_content="Sample Electives\n" + "\n".join(f"- {e}" for e in payload["electives_sample"]),
            metadata={"url": COURSE_PROGRESSIONS_URL, "category": "elective", "src": "course_progressions"}
        ))
    if payload["career"]:
        parents.append(Document(
            page_content="Career Seminar (Required, Pass/Fail)\n" + payload["career"],
            metadata={"url": COURSE_PROGRESSIONS_URL, "category": "career", "src": "course_progressions"}
        ))

    for u in MARKETING_URLS:
        try:
            parents.extend(parse_marketing_page(u))
        except Exception as e:
            print(f"Failed page: {u} -> {e}")

    dedup = []
    seen = set()
    for d in parents:
        key = (d.page_content, d.metadata.get("url",""), d.metadata.get("category",""))
        if key not in seen:
            seen.add(key); dedup.append(d)
    return dedup

def chunk_docs(parents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700, chunk_overlap=80, separators=["\n\n","\n"," ",""]
    )
    children: List[Document] = []
    for d in parents:
        parts = splitter.split_text(d.page_content)
        for i, part in enumerate(parts):
            md = dict(d.metadata)
            md["child_id"] = f"{md.get('category','')}_{i}"
            md["parent_title"] = d.page_content.split("\n", 1)[0][:160]
            children.append(Document(page_content=part, metadata=md))
    return children

def make_retriever(children: List[Document]) -> EnsembleRetriever:
    embedding_model = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
        query_instruction="Represent this question for searching relevant passages:"
    )
    vs = Chroma.from_documents(
        documents=children,
        embedding=embedding_model,
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    dense = vs.as_retriever(search_type="mmr", search_kwargs={"k": 20, "fetch_k": 60})
    bm25 = BM25Retriever.from_documents(children); bm25.k = 25
    return EnsembleRetriever(retrievers=[dense, bm25], weights=[0.45, 0.55])

def build_qa(retriever: LCBaseRetriever) -> RetrievalQA:
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are answering questions about UChicago's MS in Applied Data Science.\n"
            'Answer ONLY with facts from the context. If the answer isn\'t present, say '
            '"I couldn\'t find that in the program pages." Keep answers concise.\n\n'
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        ),
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
    )

def get_chain() -> RetrievalQA:
    """Convenience for the UI: build everything and return a ready QA chain."""
    parents = build_parents()
    children = chunk_docs(parents)
    retriever = make_retriever(children)
    wrapped = PrefixedQueryRetriever(base=retriever)
    return build_qa(wrapped)

__all__ = [
    "build_parents",
    "chunk_docs",
    "make_retriever",
    "PrefixedQueryRetriever",
    "build_qa",
    "get_chain",
    "COURSE_PROGRESSIONS_URL",
    "MARKETING_URLS",
    "TUITION_URL",
    "APPLY_URL",
    "PERSIST_DIR",
]
