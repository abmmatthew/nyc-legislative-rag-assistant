import re
import pickle
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer


def extract_short_title(chunk_text):
    text = str(chunk_text)
    m = re.search(r"(A Local Law.*)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"Text:\s*(.*)", text, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return text[:300].strip()


def load_pipeline(faiss_path, meta_path, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    index = faiss.read_index(faiss_path)
    with open(meta_path, "rb") as f:
        df_chunks = pickle.load(f)

    embed_model = SentenceTransformer(model_name)

    df_title_lookup = df_chunks.copy()
    df_title_lookup["short_title"] = df_title_lookup["chunk_text"].apply(extract_short_title)

    return index, df_chunks, df_title_lookup, embed_model


def retrieve(query, index, df_chunks, embed_model, k=8):
    q = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idx = index.search(q, k)

    rows = []
    for score, i in zip(scores[0], idx[0]):
        row = df_chunks.iloc[int(i)]
        rows.append({
            "score": float(score),
            "file_id": row["file_id"],
            "law_number": row["law_number"],
            "doc_prefix": row["doc_prefix"],
            "chunk_id": row["chunk_id"],
            "chunk_text": row["chunk_text"],
        })
    return pd.DataFrame(rows)


def lexical_title_search(query, df_title_lookup, top_n=5):
    q = query.lower()
    q_terms = set(re.findall(r"[a-z0-9]+", q))

    def score_title(title):
        t = str(title).lower()
        t_terms = set(re.findall(r"[a-z0-9]+", t))
        overlap = len(q_terms & t_terms)
        bonus = 0

        if "basement" in q and "cellar" in q and "habitable" in q:
            if "convert existing basement or cellar apartments to habitable dwelling units" in t:
                bonus += 20
            if "pilot program" in t and "habitable dwelling units" in t:
                bonus += 10

        if "unoccupied dwelling unit" in q or ("unoccupied" in q and "inspection" in q):
            if "inspection of unoccupied dwelling units" in t:
                bonus += 20
            if "unoccupied dwelling units" in t:
                bonus += 10

        if "ancillary dwelling unit" in q or "ancillary dwelling units" in q:
            if "construction of ancillary dwelling units" in t:
                bonus += 20
            if "cellar ancillary dwelling units" in t:
                bonus += 12

        if (
            "occupancy of cellar ancillary dwelling units" in q
            or "cellar ancillary dwelling units" in q
        ):
            if "occupancy of cellar ancillary dwelling units in newly constructed one- and two-family dwellings" in t:
                bonus += 25
            if "occupancy of cellar ancillary dwelling units" in t:
                bonus += 18
            if "newly constructed one- and two-family dwellings" in t:
                bonus += 10

        return overlap + bonus

    temp = df_title_lookup.copy()
    temp["lexical_score"] = temp["short_title"].apply(score_title)
    temp = temp.sort_values("lexical_score", ascending=False)

    return temp.head(top_n)[
        ["file_id", "law_number", "doc_prefix", "chunk_id", "chunk_text", "short_title", "lexical_score"]
    ].reset_index(drop=True)


def detect_query_intent(query):
    q = query.lower()

    if (
        "occupancy of cellar ancillary dwelling units" in q
        or "cellar ancillary dwelling units" in q
        or ("newly constructed" in q and "one- and two-family dwellings" in q)
    ):
        return "cellar_new_construction"

    if ("basement" in q or "cellar" in q) and ("habitable" in q or "convert" in q or "converting" in q):
        return "basement_conversion"

    if "unoccupied dwelling unit" in q or ("unoccupied" in q and "inspection" in q):
        return "unoccupied_inspection"

    if "ancillary dwelling unit" in q or "ancillary dwelling units" in q:
        return "adu"

    if "building code" in q and "fire code" in q:
        return "building_fire_code"

    return "general"


def rerank_results(query, results_df):
    df = results_df.copy()
    intent = detect_query_intent(query)

    def bonus(row):
        text = str(row["chunk_text"]).lower()
        score = 0.0

        q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        t_terms = set(re.findall(r"[a-z0-9]+", text))
        score += 0.01 * len(q_terms & t_terms)

        if "committee on housing and buildings" in text:
            score += 0.08

        if intent == "cellar_new_construction":
            if "occupancy of cellar ancillary dwelling units in newly constructed one- and two-family dwellings" in text:
                score += 0.60
            if "occupancy of cellar ancillary dwelling units" in text:
                score += 0.35
            if "cellar ancillary dwelling units" in text:
                score += 0.25
            if "newly constructed one- and two-family dwellings" in text:
                score += 0.25
            if "construction of ancillary dwelling units" in text:
                score += 0.08
            if "pilot program to convert existing basement or cellar apartments" in text:
                score -= 0.12

        elif intent == "adu":
            if "construction of ancillary dwelling units" in text:
                score += 0.40
            if "ancillary dwelling units" in text:
                score += 0.25
            if "cellar ancillary dwelling units" in text:
                score += 0.18
            if "basement or cellar apartments" in text:
                score += 0.10

        elif intent == "basement_conversion":
            if "convert existing basement or cellar apartments to habitable dwelling units" in text:
                score += 0.45
            if "pilot program" in text and "habitable dwelling units" in text:
                score += 0.25
            if "basement or cellar apartments" in text:
                score += 0.22

        elif intent == "unoccupied_inspection":
            if "inspection of unoccupied dwelling units" in text:
                score += 0.45
            if "unoccupied dwelling units" in text:
                score += 0.30
            if "requiring inspection" in text:
                score += 0.20

        elif intent == "building_fire_code":
            if "amend the building code" in text and "fire code" in text:
                score += 0.45
            if "building code" in text:
                score += 0.18
            if "fire code" in text:
                score += 0.18

        return score

    df["rerank_bonus"] = df.apply(bonus, axis=1)
    df["final_score"] = df["score"] + df["rerank_bonus"]
    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
    return df


def hybrid_retrieve(query, index, df_chunks, df_title_lookup, embed_model, semantic_k=8, lexical_k=5):
    semantic_results = retrieve(query, index, df_chunks, embed_model, k=semantic_k).copy()
    semantic_results["source_method"] = "semantic"

    lexical_results = lexical_title_search(query, df_title_lookup, top_n=lexical_k).copy()
    lexical_results["score"] = lexical_results["lexical_score"].astype(float)
    lexical_results["source_method"] = "lexical"

    combined = pd.concat([semantic_results, lexical_results], ignore_index=True, sort=False)
    combined = combined.sort_values("score", ascending=False)
    combined = combined.drop_duplicates(subset=["chunk_id"], keep="first").reset_index(drop=True)
    combined = rerank_results(query, combined)
    return combined


def build_final_answer(query, index, df_chunks, df_title_lookup, embed_model, semantic_k=8, lexical_k=5):
    results = hybrid_retrieve(query, index, df_chunks, df_title_lookup, embed_model, semantic_k, lexical_k)
    top = results.head(3).copy()

    bullets = []
    for _, row in top.iterrows():
        bullets.append(
            f"- {row['file_id']} ({row['law_number']}): {extract_short_title(row['chunk_text'])}"
        )

    answer = (
        f"Question: {query}\n\n"
        f"Best matches:\n"
        + "\n".join(bullets)
        + "\n\n"
        + "Recommended primary answer: "
        + f"{top.iloc[0]['file_id']} ({top.iloc[0]['law_number']})"
    )
    return answer, results
