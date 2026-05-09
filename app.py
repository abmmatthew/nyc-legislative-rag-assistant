from pathlib import Path
import json
import streamlit as st

from nyc_legistar_pipeline import load_pipeline, build_final_answer

DRIVE_DIR = Path("/content/drive/MyDrive/nyc_legistar_text")
FAISS_PATH = DRIVE_DIR / "nyc_legistar_faiss.index"
META_PATH = DRIVE_DIR / "nyc_legistar_chunk_metadata.pkl"
LAST_QUERY_PATH = DRIVE_DIR / "last_streamlit_query.json"

st.set_page_config(
    page_title="NYC Legislative RAG Assistant",
    page_icon="📘",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading retrieval pipeline...")
def load_all():
    return load_pipeline(
        faiss_path=str(FAISS_PATH),
        meta_path=str(META_PATH),
    )

def shorten_text(text: str, max_len: int = 450) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."

st.title("NYC Legislative RAG Assistant")
st.caption("Hybrid lexical + semantic retrieval over the NYC legislative corpus")

missing = []
if not FAISS_PATH.exists():
    missing.append(str(FAISS_PATH))
if not META_PATH.exists():
    missing.append(str(META_PATH))

if missing:
    st.error("Required data files are missing.")
    for item in missing:
        st.code(item)
    st.stop()

index, df_chunks, df_title_lookup, embed_model = load_all()

with st.sidebar:
    st.header("Settings")
    semantic_k = st.slider("Semantic retrieval depth", 3, 15, 8)
    lexical_k = st.slider("Lexical retrieval depth", 3, 10, 5)
    top_n_sources = st.slider("Show top sources", 3, 10, 5)

    st.divider()
    example_queries = [
        "Which local law relates to ancillary dwelling units?",
        "Which law is about converting basement or cellar apartments to habitable dwelling units?",
        "Which local law amends the building code and fire code?",
        "Which enacted item concerns unoccupied dwelling unit inspections?",
        "Which law addresses occupancy of cellar ancillary dwelling units?",
    ]
    selected_example = st.selectbox("Choose an example", [""] + example_queries, index=0)

if "query" not in st.session_state:
    st.session_state.query = ""

if selected_example:
    st.session_state.query = selected_example

query = st.text_area(
    "Ask a question about the NYC legislative corpus",
    value=st.session_state.query,
    height=100,
)

col1, col2 = st.columns([1, 1])
with col1:
    run_clicked = st.button("Run query", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.query = ""
    st.rerun()

if run_clicked:
    st.session_state.query = query

if st.session_state.query:
    with open(LAST_QUERY_PATH, "w", encoding="utf-8") as f:
        json.dump({"query": st.session_state.query}, f)

    answer, results = build_final_answer(
        st.session_state.query,
        index=index,
        df_chunks=df_chunks,
        df_title_lookup=df_title_lookup,
        embed_model=embed_model,
        semantic_k=semantic_k,
        lexical_k=lexical_k,
    )

    st.subheader("Answer")
    st.text(answer)

    st.subheader("Top sources")
    display_cols = ["file_id", "law_number", "doc_prefix", "source_method", "final_score", "chunk_text"]
    top_df = results.head(top_n_sources)[display_cols].copy()
    top_df["chunk_text"] = top_df["chunk_text"].apply(lambda x: shorten_text(x, 400))
    st.dataframe(top_df, use_container_width=True)

    st.subheader("Source excerpts")
    for i, (_, row) in enumerate(results.head(top_n_sources).iterrows(), start=1):
        with st.expander(f"{i}. {row['file_id']} ({row['law_number']})", expanded=(i == 1)):
            st.write(f"**Document type:** {row['doc_prefix']}")
            st.write(f"**Source method:** {row['source_method']}")
            st.write(f"**Final score:** {row['final_score']:.3f}")
            st.write(row["chunk_text"])
else:
    st.info("Enter a question or choose an example query from the sidebar.")
