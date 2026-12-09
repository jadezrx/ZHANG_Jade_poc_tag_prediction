"""Application Streamlit : prédiction du tag principal d'un post Stack Overflow à partir de son titre.

Lancer depuis la racine du projet :
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit n'ajoute que le dossier app/ au chemin d'import : on ajoute la racine pour importer src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import TagPredictor  # noqa: E402

MAX_LEN = 300       # mêmes limites que l'API
MAX_BATCH = 100
TOP_N = 3

st.set_page_config(page_title="Stack Overflow tag prediction", page_icon="🏷️")


@st.cache_resource
def load_predictor() -> TagPredictor:
    """Chargé une seule fois, puis partagé entre toutes les sessions."""
    return TagPredictor()


predictor = load_predictor()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Le modèle")
    st.write("TF-IDF (mots + caractères) et régression logistique, entraîné sur 2 289 titres Stack Overflow.")
    st.markdown("Sur le jeu de test (491 posts) :\n"
                "- **F1 macro** : 0.504\n"
                "- **Accuracy** : 54.6 %\n"
                "- **Top-3 accuracy** : 72.5 %")
    st.caption("Le bon tag est donc dans les 3 propositions environ 7 fois sur 10.")
    with st.expander(f"Les {len(predictor.tags)} tags reconnus"):
        st.write(", ".join(f"`{t}`" for t in predictor.tags))

# ---------------------------------------------------------------- page principale
st.title("🏷️ Prédiction de tag Stack Overflow")
st.write(f"Écris le titre d'une question : l'application propose ses {TOP_N} tags principaux les plus probables.")

single, batch = st.tabs(["Un titre", "Plusieurs titres"])

with single:
    with st.form("single"):
        title = st.text_input("Titre de la question", placeholder="How to parse JSON in Python?", max_chars=MAX_LEN)
        submitted = st.form_submit_button("Prédire", type="primary")
    if submitted:
        if not title.strip():
            st.warning("Écris un titre.")
        else:
            [tags] = predictor.predict([title.strip()], n=TOP_N)
            for rank, (tag, proba) in enumerate(tags, start=1):
                st.progress(proba, text=f"**{rank}. `{tag}`** : {proba:.1%}")

with batch:
    st.write(f"Un titre par ligne, ou un fichier CSV avec une colonne `title` (jusqu'à {MAX_BATCH} titres).")
    text = st.text_area("Titres", height=150,
                        placeholder="SELECT with JOIN in MySQL\nAndroid RecyclerView not showing")
    uploaded = st.file_uploader("ou un fichier CSV", type="csv")

    if st.button("Prédire tout", type="primary"):
        if uploaded is not None:
            frame = pd.read_csv(uploaded)
            if "title" not in frame.columns:
                st.error("Le CSV doit contenir une colonne `title`.")
                st.stop()
            titles = frame["title"].dropna().astype(str).tolist()
        else:
            titles = text.splitlines()
        titles = [t.strip()[:MAX_LEN] for t in titles if t.strip()]

        if not titles:
            st.warning("Aucun titre à prédire.")
        elif len(titles) > MAX_BATCH:
            st.error(f"{len(titles)} titres : le maximum est {MAX_BATCH}.")
        else:
            results = predictor.predict(titles, n=TOP_N)
            table = pd.DataFrame([
                {"titre": t, **{f"tag {i}": f"{tag} ({p:.0%})" for i, (tag, p) in enumerate(tags, start=1)}}
                for t, tags in zip(titles, results)
            ])
            st.dataframe(table, hide_index=True)
            st.download_button("Télécharger en CSV", table.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")
