"""Streamlit UI for the tag suggestion API.

Run:  .venv/Scripts/python.exe -m streamlit run tagsuggest/ui.py   (with the API running, see README)
      (python -m: Windows application control blocks .venv/Scripts/streamlit.exe)
Config: TAGSUGGEST_API_URL (default http://127.0.0.1:8000)
        TAGSUGGEST_SHOW_API_URL=0 hides the API URL from the sidebar (set by tagsuggest.serve, whose API is internal)
"""
import os

import pandas as pd
import streamlit as st

from tagsuggest.client import ApiError, TagSuggestClient, results_to_csv

API_URL = os.environ.get("TAGSUGGEST_API_URL", "http://127.0.0.1:8000")  # not localhost: on Windows it tries IPv6 first (+2 s per call)
SHOW_API_URL = os.environ.get("TAGSUGGEST_SHOW_API_URL", "1") != "0"
MODEL_LABELS = {"data_science": "Data science (TF-IDF + LogReg)",
                "data_science_10k": "Data science, 10 000 Questions", "bert": "BERT fine-tuné"}


@st.cache_resource
def get_client(url: str) -> TagSuggestClient:
    return TagSuggestClient(url)


def tags_table(tags: list[dict]) -> None:
    st.dataframe(
        pd.DataFrame(tags), hide_index=True,
        column_config={"tag": "Tag", "probability": st.column_config.ProgressColumn(
            "Probabilité", min_value=0.0, max_value=1.0, format="percent")},
    )


st.set_page_config(page_title="Suggestion de Tags", page_icon="🏷️")
st.title("Suggestion de Tags Stack Overflow")
st.caption("Propose les Tags d'une Question à partir de son seul Titre.")

client = get_client(API_URL)
try:
    health = client.health()
except ApiError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    model = st.radio("Modèle", health["models"], index=health["models"].index(health["default_model"]),
                     format_func=lambda m: MODEL_LABELS.get(m, m))
    # One slider per model, starting at that model's Threshold (tuned on val), so changing model resets it.
    default_threshold = health["thresholds"][model]
    threshold_key = f"threshold_{model}"
    st.session_state.setdefault(threshold_key, default_threshold)
    threshold = st.slider("Seuil de probabilité", 0.0, 1.0, step=0.005, format="%.3f", key=threshold_key,
                          help="Un Tag est suggéré si sa probabilité atteint ce seuil. "
                               "Il y a toujours au moins 1 et au plus 5 Tags.")
    st.button(f"Revenir au seuil du modèle ({default_threshold:.3f})", key="reset_threshold",
              disabled=threshold == default_threshold,
              on_click=lambda: st.session_state.update({threshold_key: default_threshold}))
    if SHOW_API_URL:
        st.caption(f"API : {API_URL}")

single, batch = st.tabs(["Un Titre", "Fichier"])

with single:
    with st.form("single"):
        title = st.text_input("Titre de la Question", placeholder="How do I parse JSON in Python?", max_chars=300)
        submitted = st.form_submit_button("Suggérer les Tags", type="primary")
    if submitted:
        if not title.strip():
            st.warning("Saisis un Titre.")
        else:
            try:
                tags_table(client.suggest(title, model, threshold)["tags"])
            except ApiError as e:
                st.error(str(e))

with batch:
    uploaded = st.file_uploader("Fichier CSV (UTF-8) avec une colonne `title`", type="csv")
    if uploaded is not None and st.button("Suggérer les Tags du fichier", type="primary"):
        try:
            results = client.suggest_batch(uploaded.getvalue(), uploaded.name, model, threshold)["results"]
        except ApiError as e:
            st.error(str(e))
        else:
            st.success(f"{len(results)} Titres traités.")
            st.dataframe(pd.DataFrame({"Titre": [r["title"] for r in results],
                                       "Tags suggérés": [[t["tag"] for t in r["tags"]] for r in results]}),
                         hide_index=True, column_config={"Tags suggérés": st.column_config.ListColumn()})
            st.download_button("Télécharger les résultats (CSV)", results_to_csv(results),
                               file_name="suggested_tags.csv", mime="text/csv",
                               on_click="ignore")  # no rerun: results stay on screen
