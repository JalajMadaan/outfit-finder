"""UI 1: search with plain OpenAI CLIP (model A, zero-shot, no training on our data).

Shows the 10 demo searches (5 pass, 5 fail) and a free-text box. For demo
searches, each result is marked right/wrong from the labels, and the search gets
a pass/fail badge (top-1 right AND at least 3 of the top 5 right).

The app only calls search_service; it never touches CLIP or FAISS directly.

Run: streamlit run apps/ui1_raw_clip.py
"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import score_query  # noqa: E402  (same pass rule as the results table)
from search_service import get_searcher, search_text  # noqa: E402

MODEL = "a"
K = 5


@st.cache_resource  # load CLIP + index once per server, not on every click
def load() -> None:
    get_searcher(MODEL)


@st.cache_data
def load_demo() -> tuple[list[dict], dict[str, set[str]]]:
    """The 10 demo searches, and the right answers for every test query."""
    demo = json.load(open(ROOT / "data/demo_queries.json"))
    relevant = {q["query"]: set(q["relevant"]) for q in map(json.loads, open(ROOT / "data/test_queries.jsonl"))}
    return demo, relevant


def show_results(results: list[dict], relevant: set[str] | None) -> None:
    """Top-5 cards: picture (or placeholder), class, score, right/wrong mark."""
    for rank, (col, r) in enumerate(zip(st.columns(K), results), start=1):
        with col:
            if r["image_url"]:
                st.image(r["image_url"], width="stretch")
            else:
                st.info("No image from the shop")
            mark = "" if relevant is None else (" ✅" if r["id"] in relevant else " ❌")
            st.markdown(f"**{rank}. {r['class'].replace('_', ' ')}**{mark}")
            st.caption(f"score {r['score']:.3f} · {r['id']}")
            if r["title"]:
                st.caption(r["title"][:70])
            if r["image_url"]:
                st.markdown(f"[original image]({r['image_url']})")


st.set_page_config(page_title="Outfit Finder · plain CLIP", layout="wide")
st.title("Shaadi & Festival Outfit Finder")
st.write("**Model A: plain OpenAI CLIP (ViT-B/32), zero-shot.** It has never seen our data. "
         "It searches 7,500 Indian ethnic-wear products it was never trained on.")

with st.spinner("Loading CLIP and the search index…"):
    load()
demo, relevant_by_query = load_demo()

st.subheader("Demo searches")
st.caption("Easy → hard. Badge = what the labels say about plain CLIP: ✅ pass, ❌ fail.")
for row in (demo[:5], demo[5:]):
    for col, d in zip(st.columns(5), row):
        badge = "✅" if d["model_a_pass"] else "❌"
        if col.button(f"{badge} {d['query']}", width="stretch", help=d["why"]):
            st.session_state["query"] = d["query"]

query = st.text_input("Or type your own search (English or Hinglish)", key="query",
                      placeholder="e.g. sangeet ke liye pastel lehenga")

if query:
    results = search_text(query, MODEL, k=10)          # top 10 for the score, show top 5
    relevant = relevant_by_query.get(query)            # None for free text: no labels
    st.subheader(f"Top {K} for “{query}”")
    if relevant is not None:
        s = score_query([r["id"] for r in results], relevant)
        verdict = "✅ PASS" if s["demo_pass"] else "❌ FAIL"
        st.markdown(f"**{verdict}** · {int(s['precision@5'] * 5)} of 5 right · "
                    f"rule: top-1 right and at least 3 of 5 right")
    else:
        st.caption("Free-text search: no labels, so no right/wrong marks.")
    show_results(results[:K], relevant)
