"""Optional Streamlit chat UI for WellBot.

It reuses the logic in ../assistant.py, so the command-line chat and this UI
always give the same answers. Run from the project folder:

    streamlit run streamlit_app/app.py
"""
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st  # noqa: E402

from assistant import (DISCLAIMER, KNOWLEDGE_BASE_PATH, MIN_SCORE,  # noqa: E402
                       Retriever, answer, load_knowledge_base)

SAMPLE_MESSAGES = [
    "Namaste",
    "What is Kaya Kalpa?",
    "I can't sleep at night",
    "How do I fix my car engine?",
    "Who won the cricket match?",
]
INTENTS = {  # label, background, text colour
    "greeting": ("👋 Greeting", "#E3F2FD", "#0D47A1"),
    "health_question": ("🌿 Health question", "#E0F2E9", "#1B5E3B"),
    "off_topic": ("🚫 Off topic", "#FDECEA", "#B71C1C"),
}
PIPELINE = [
    ("1. Plan", "Greeting, health question or off topic?"),
    ("2. Retrieve", "TF-IDF + cosine similarity finds close articles."),
    ("3. Check", f"Scores below {MIN_SCORE} are dropped."),
    ("4. Answer", "Reply from the best article, with sources."),
]

CSS = """
<style>
.hero {background: linear-gradient(135deg, #2E7D5B 0%, #4FA37C 60%, #8BC9A4 100%);
       padding: 1.6rem 1.8rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;
       box-shadow: 0 6px 18px rgba(46,125,91,.25);}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;}
.hero p {margin: .3rem 0 0 0; opacity: .95; font-size: 1.02rem;}
.card {background: white; border-radius: 14px; padding: 1rem 1.1rem; height: 100%;
       border: 1px solid #D5E8DC; box-shadow: 0 2px 8px rgba(0,0,0,.04);}
.card b {color: #1B5E3B;}
.pill {display: inline-block; padding: .15rem .7rem; border-radius: 999px;
       font-size: .8rem; font-weight: 600; margin-bottom: .4rem;}
.source {background: #F1F8F4; border-left: 4px solid #2E7D5B; border-radius: 8px;
         padding: .45rem .8rem; margin: .3rem 0; font-size: .9rem;}
.disclaimer {font-size: .8rem; color: #6B7C74; border-top: 1px dashed #BFD6C8;
             margin-top: .6rem; padding-top: .4rem;}
.stButton > button {border-radius: 999px; border: 1px solid #2E7D5B; color: #1B5E3B;
                    background: white;}
.stButton > button:hover {background: #2E7D5B; color: white; border-color: #2E7D5B;}
</style>
"""


@st.cache_resource
def get_library():
    articles = load_knowledge_base(KNOWLEDGE_BASE_PATH)
    return articles, Retriever(articles)


def score_lookup(retriever, articles, message):
    """Cosine score of every article for a message, to show relevance bars."""
    results = retriever.search(message, top_k=len(articles))
    return {article["id"]: score for article, score in results}


def show_result(entry, articles_by_id):
    """Render one WellBot reply: intent pill, text, disclaimer and sources."""
    result = entry["result"]
    label, background, colour = INTENTS[result["intent"]]
    st.markdown(f'<span class="pill" style="background:{background};'
                f'color:{colour}">{label}</span>', unsafe_allow_html=True)
    body = result["reply"].replace(DISCLAIMER, "").strip()
    st.markdown(body)
    if DISCLAIMER in result["reply"]:
        st.markdown(f'<div class="disclaimer">ℹ️ {DISCLAIMER}</div>',
                    unsafe_allow_html=True)
    if result["sources"]:
        st.markdown("**📚 Sources**")
        for source_id in result["sources"]:
            article = articles_by_id[source_id]
            score = entry["scores"][source_id]
            st.markdown(f'<div class="source"><b>{source_id}</b> · '
                        f'{article["title"]} · <i>{article["tradition"]}</i> '
                        f'· relevance {score:.2f}</div>', unsafe_allow_html=True)
            st.progress(min(score, 1.0))


def sample_buttons(prefix):
    """A column of sample-question buttons; returns the clicked one or None."""
    clicked = None
    for sample in SAMPLE_MESSAGES:
        if st.button(sample, key=f"{prefix}-{sample}", use_container_width=True):
            clicked = sample
    return clicked


def render_sidebar(articles):
    """Sidebar: pipeline, library browser, controls. Returns a clicked sample."""
    with st.sidebar:
        st.markdown("## 🌿 WellBot")
        st.caption("Offline wellness assistant · TF-IDF search")
        st.markdown("### How it works")
        for title, detail in PIPELINE:
            st.markdown(f"**{title}**  \n{detail}")
        with st.expander("📖 Article library (10)"):
            for article in articles:
                st.markdown(f"**{article['id']}** · {article['title']}  \n"
                            f"*{article['tradition']}*")
        st.markdown("### Try a sample")
        clicked = sample_buttons("side")
        st.divider()
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    return clicked


def render_welcome(articles):
    """Empty-state screen: feature cards and tradition coverage."""
    columns = st.columns(3)
    cards = [
        ("🔍 Finds the right article",
         "TF-IDF search matches your question to 10 trusted articles."),
        ("🛡️ Knows its limits",
         "If nothing is relevant it says so instead of making things up."),
        ("📚 Shows its sources",
         "Every answer names the tradition and the article ids it used."),
    ]
    for column, (title, text) in zip(columns, cards):
        column.markdown(f'<div class="card"><b>{title}</b><br>{text}</div>',
                        unsafe_allow_html=True)
    traditions = Counter(article["tradition"] for article in articles)
    st.markdown("&nbsp;")
    st.markdown("**Traditions covered:** " + " · ".join(
        f"{name} ({count})" for name, count in traditions.items()))
    st.markdown("**Start with a question below, or try a sample:**")
    return sample_buttons("main")


def main():
    st.set_page_config(page_title="WellBot", page_icon="🌿", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🌿 WellBot</h1>'
                '<p>Ask about yoga, Ayurveda, Siddha, sleep, stress or '
                'digestion. Answers come only from a trusted library.</p></div>',
                unsafe_allow_html=True)

    articles, retriever = get_library()
    articles_by_id = {article["id"]: article for article in articles}
    if "history" not in st.session_state:
        st.session_state.history = []

    sample = render_sidebar(articles)
    if not st.session_state.history:
        sample = render_welcome(articles) or sample

    for entry in st.session_state.history:
        with st.chat_message("user"):
            st.write(entry["message"])
        with st.chat_message("assistant", avatar="🌿"):
            show_result(entry, articles_by_id)

    message = st.chat_input("Ask a wellness question...") or sample
    if message:
        entry = {"message": message, "result": answer(message, retriever),
                 "scores": score_lookup(retriever, articles, message)}
        st.session_state.history.append(entry)
        st.rerun()


main()
