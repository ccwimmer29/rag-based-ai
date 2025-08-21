import os
import time
import textwrap
import streamlit as st
from dotenv import load_dotenv

# ---- Your backend (imported) ----
# Move your helpers into rag_msads.py:
#   - build_parents, chunk_docs, make_retriever, PrefixedQueryRetriever, build_qa
#   - MARKETING_URLS, COURSE_PROGRESSIONS_URL, TUITION_URL, APPLY_URL
from rag_msads import (
    build_parents, chunk_docs, make_retriever, PrefixedQueryRetriever, build_qa
)

# -------------- Config --------------
st.set_page_config(
    page_title="MSADS RAG Chat",
    page_icon="🎓",
    layout="wide"
)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

PERSIST_DIR = "chroma_msads_unified"   # same as in your backend

TEST_QUESTIONS = [
    "What are the core courses in the MS in Applied Data Science program?",
    "List the foundational courses for the MSADS program.",
    "Give some example electives offered.",
    "Is there a Career Seminar requirement and can it be waived?",
    "What is required for the capstone in the MSADS program?",
    "How much is the tuition and what financial aid is available?",
    "When are the application deadlines?",
    "What are the application requirements?",
    "If I’m in the in-person program, can I take an online course?"
]

CATEGORY_CHIPS = [
    ("Core", "Core Courses — "),
    ("Foundational", "Foundational Courses — "),
    ("Elective", "Elective Courses — "),
    ("Capstone", "Capstone — "),
    ("Career", "Career — "),
    ("Tuition", "Tuition — "),
    ("Deadlines", "Deadlines — "),
    ("Admissions", "Admissions — "),
]

# -------------- Caching --------------
@st.cache_resource(show_spinner=False)
def _build_index():
    """Build parents -> children -> retriever -> QA once per process."""
    with st.spinner("Building corpus and index… (first run can take a minute)"):
        parents = build_parents()
        children = chunk_docs(parents)
        retriever = make_retriever(children)
        wrapped = PrefixedQueryRetriever(base=retriever)
        qa = build_qa(wrapped)
    return qa

@st.cache_resource(show_spinner=False)
def _load_or_build_index(force_rebuild: bool = False):
    """Load persistent Chroma (implicitly via make_retriever) or rebuild."""
    if force_rebuild:
        # Easiest rebuild path: rebuild everything fresh
        return _build_index()
    # Try to load (make_retriever will open existing Chroma if present)
    try:
        return _build_index()
    except Exception:
        # If loading fails, rebuild
        return _build_index()

# -------------- Sidebar --------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    if not OPENAI_API_KEY:
        st.warning("No `OPENAI_API_KEY` found. Set it in your .env.", icon="⚠️")

    show_k_sources = st.slider(
        "Max citations to display", min_value=2, max_value=6, value=2, step=1
    )
    strict_mode = st.toggle(
        "Strict (refuse if answer not in context)", value=True,
        help="If true, the model will explicitly say it couldn't find the answer in the pages."
    )
    st.divider()
    rebuild = st.button("🔄 Rebuild index")
    st.caption("Rebuild scrapes pages and re-embeds. Use sparingly.")

# -------------- Header --------------
st.markdown(
    """
    # 🎓 MSADS Program Q&A (RAG)
    Ask a question about UChicago’s **MS in Applied Data Science**.  
    Answers are grounded in official program pages with citations.
    """
)

# -------------- Index --------------
qa_chain = _load_or_build_index(force_rebuild=rebuild)

# -------------- Input row --------------
col1, col2 = st.columns([4, 2], gap="large")

with col1:
    query = st.text_input(
        "Your question",
        placeholder="e.g., What are the core courses?",
        label_visibility="visible",
    )
with col2:
    st.markdown("**Category hints (optional)**")
    chip_cols = st.columns(4)
    hint_prefix = st.session_state.get("hint_prefix", "")
    for i, (label, prefix) in enumerate(CATEGORY_CHIPS):
        if chip_cols[i % 4].button(label):
            st.session_state["hint_prefix"] = prefix

hint_prefix = st.session_state.get("hint_prefix", "")

def _decorate_question(q: str, prefix: str) -> str:
    # Your retriever already auto-hints; this just helps UX if the user wants to force it.
    if prefix and not q.lower().startswith(prefix.lower()):
        return f"{prefix}{q}"
    return q

# -------------- Actions --------------
go = st.button("🔍 Get answer", type="primary", use_container_width=True)

st.divider()
st.markdown("#### Examples")
ex_cols = st.columns(3)
for i, q in enumerate(TEST_QUESTIONS):
    if ex_cols[i % 3].button(f"Use: {q[:34]}…"):
        st.session_state["hint_prefix"] = ""
        st.session_state["last_query"] = q
        query = q
        go = True

# -------------- Q/A + History storage --------------
if "history" not in st.session_state:
    st.session_state["history"] = []

def _pretty_source(doc):
    url = doc.metadata.get("url", "")
    cat = doc.metadata.get("category", "unknown")
    src = doc.metadata.get("src", "unknown")
    parent = doc.metadata.get("parent_title", "")
    snippet = (doc.page_content or "").strip()
    if len(snippet) > 400:
        snippet = snippet[:400] + "…"
    return url, cat, src, parent, snippet

def _answer_with_sources(q_in: str):
    t0 = time.time()
    res = qa_chain.invoke({"query": q_in})
    dt = time.time() - t0
    ans = (res or {}).get("result", "").strip()
    srcs = (res or {}).get("source_documents", []) or []

    # Strict mode: if the chain didn't provide an answer, or looks ungrounded, tell the user.
    if strict_mode and (not ans or "couldn't find" in ans.lower()):
        if not ans:
            ans = "I couldn't find that in the program pages."
    return ans, srcs, dt

# -------------- Run query --------------
if go and query.strip():
    q_user = _decorate_question(query.strip(), st.session_state.get("hint_prefix", ""))
    with st.spinner("Thinking…"):
        answer, docs, elapsed = _answer_with_sources(q_user)

    # Store in session history
    st.session_state["history"].insert(0, {
        "q": query.strip(),
        "hint": st.session_state.get("hint_prefix", ""),
        "a": answer,
        "docs": docs[:show_k_sources],
        "elapsed": elapsed
    })

# -------------- Render most recent --------------
if st.session_state["history"]:
    latest = st.session_state["history"][0]
    st.markdown("## Answer")
    safe = latest["a"].replace("$", r"\$")
    st.markdown(safe)
    st.caption(f"Response time: {latest['elapsed']:.2f}s")

    st.markdown("### Sources")
    if not latest["docs"]:
        st.info("No citations returned for this answer.")
    else:
        for i, d in enumerate(latest["docs"], start=1):
            url, cat, src, parent, snippet = _pretty_source(d)
            with st.expander(f"[{i}] {cat} · {src} · {url}"):
                if parent:
                    st.markdown(f"**Section:** {parent}")
                st.markdown(f"**URL:** {url}")
                st.markdown("**Snippet:**")
                st.code(textwrap.fill(snippet, 110))

    st.divider()
    st.markdown("### Recent questions")
    for item in st.session_state["history"][1:6]:
        with st.expander(item["q"]):
            st.write(item["a"])
            if item["docs"]:
                st.caption(f"{len(item['docs'])} sources shown")

else:
    st.info("Ask a question above or click an example to get started.")
