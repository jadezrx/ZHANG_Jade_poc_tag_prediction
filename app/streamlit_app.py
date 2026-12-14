"""Application Streamlit : prédiction du tag principal d'un post Stack Overflow à partir de son titre.

Lancer depuis la racine du projet :
    streamlit run app/streamlit_app.py

Si la variable d'environnement API_URL est définie (sur Render), l'app appelle l'API de prédiction.
Sinon, elle charge les modèles elle-même (en local, sur Streamlit Cloud, dans les tests).
Le thème « nuit étoilée » (CSS, décor, cartes) est dans app/theme.py.
Le modèle se choisit dans la barre latérale. Le modèle BERT n'apparaît que si torch et transformers
sont installés, donc en local seulement (pas dans app/requirements.txt ni dans l'API sur Render).
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit n'ajoute que le dossier app/ au chemin d'import : on ajoute la racine pour importer src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.api_client import ApiPredictor  # noqa: E402
from src.registry import available_models, describe, load_predictor as load_local  # noqa: E402
from app import theme  # noqa: E402

API_URL = os.environ.get("API_URL")

MAX_LEN = 300       # mêmes limites que l'API
MAX_BATCH = 100
TOP_N = 3
EXAMPLES = ["How to parse JSON in Python?", "Android RecyclerView not showing",
            "SELECT with JOIN in MySQL", "useEffect runs twice in React"]

st.set_page_config(page_title="Stack Overflow tag prediction", page_icon="✨")
st.html(theme.CSS)
with st.container(key="decor"):       # le ciel : fixé derrière la page, hors du flux
    st.markdown(theme.NIGHT_SKY, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Liste des modèles (ou réveil de l'API, jusqu'à 1 min)…")
def load_catalog(api_url: str | None) -> list[dict]:
    """Les modèles proposés : ceux de l'API, ou ceux trouvés dans models/. Le modèle ML en premier."""
    if api_url:
        return ApiPredictor(api_url).models()      # premier appel : réveille l'API si elle dort
    return [describe(m) for m in available_models()]


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_predictor(api_url: str | None, key: str):
    """Créé une seule fois par modèle, puis partagé entre toutes les sessions."""
    if api_url:
        return ApiPredictor(api_url, model=key)
    return load_local(next(m for m in available_models() if m.key == key))


try:
    catalog = load_catalog(API_URL)
except Exception as exc:     # API injoignable, en erreur, ou ancienne version sans /models
    st.error(f"L'API de prédiction ne répond pas correctement ({API_URL}). Réessaie dans une minute.")
    st.caption(f"Détail : {exc}")
    st.stop()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Le modèle")
    by_key = {m["key"]: m for m in catalog}
    key = st.selectbox("Modèle utilisé", list(by_key), format_func=lambda k: by_key[k]["name"])
    info = by_key[key]
    st.write(info["description"])
    if info.get("version"):
        trained = f", entraîné le {info['trained_at'][:10]}" if info.get("trained_at") else ""
        n_train = f" sur {info['n_train']:,} posts".replace(",", " ") if info.get("n_train") else ""
        st.caption(f"Version {info['version']}{trained}{n_train}.")
    if not any(m["family"] == "bert" for m in catalog):
        st.markdown(theme.note_html("🪐 Le modèle BERT (deep learning) n'est proposé qu'en local : "
                                    "torch est trop lourd pour les hébergements gratuits."), unsafe_allow_html=True)
    metrics = info["metrics"]
    if metrics:
        st.markdown(theme.tiles_html(metrics), unsafe_allow_html=True)
        with st.expander("En savoir plus"):
            n_test = f" ({info['n_test']:,} posts)".replace(",", " ") if info.get("n_test") else ""
            st.write(f"Mesuré sur le jeu de test{n_test}. Le bon tag est dans les 3 propositions environ "
                     f"{round(metrics['top3_accuracy'] * 10)} fois sur 10.")
            if "latence_ms_par_titre" in metrics:
                st.write(f"Latence : {metrics['latence_ms_par_titre']:.1f} ms par titre en moyenne, "
                         "mesurée lors de l'évaluation.")
    if API_URL:
        st.markdown(theme.api_link_html(API_URL), unsafe_allow_html=True)

try:
    predictor = load_predictor(API_URL, key)
except Exception as exc:
    st.error(f"Impossible de charger le modèle {info['name']}.")
    st.caption(f"Détail : {exc}")
    st.stop()

with st.sidebar:
    with st.expander(f"Les {len(predictor.tags)} tags reconnus"):
        st.write(", ".join(f"`{t}`" for t in predictor.tags))

# ---------------------------------------------------------------- page principale
st.markdown(theme.header_html(), unsafe_allow_html=True)

single, batch = st.tabs(["Un titre", "Plusieurs titres"])


def next_replay() -> int:
    """Numéro du résultat affiché : sert à relancer les animations à chaque nouveau résultat."""
    st.session_state.replay = st.session_state.get("replay", 0) + 1
    return st.session_state.replay


def use_example(example: str) -> None:
    """Une pastille remplit le champ et lance la prédiction."""
    st.session_state.title = example
    st.session_state.run_title = example


with single:
    with st.container(key="search"):
        with st.form("single", border=False):
            field, go = st.columns([5, 1], vertical_alignment="center", gap="small")
            title = field.text_input("Titre de la question", key="title", placeholder=EXAMPLES[0],
                                     max_chars=MAX_LEN, label_visibility="collapsed")
            submitted = go.form_submit_button("Prédire", type="primary", width="stretch")
    with st.container(key="chips", horizontal=True, horizontal_alignment="center"):
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example_{i}", on_click=use_example, args=(example,))

    query = title if submitted else st.session_state.pop("run_title", None)
    if query is not None:
        if not query.strip():
            st.warning("Écris un titre.")
        else:
            [tags] = predictor.predict([query.strip()], n=TOP_N)
            st.markdown(theme.cards_html(tags, replay=next_replay()), unsafe_allow_html=True)

with batch:
    st.markdown(f'<p class="hint">Un titre par ligne, ou un fichier CSV avec une colonne <code>title</code> '
                f"(jusqu'à {MAX_BATCH} titres).</p>", unsafe_allow_html=True)
    text = st.text_area("Titres", height=130, label_visibility="collapsed",
                        placeholder="SELECT with JOIN in MySQL\nAndroid RecyclerView not showing")
    uploaded = st.file_uploader("ou un fichier CSV", type="csv")

    with st.container(key="batch_go"):
        run_batch = st.button("Prédire tout", type="primary", key="predict_all")
    if run_batch:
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
            st.markdown(theme.table_html(titles, results, replay=next_replay()), unsafe_allow_html=True)
            table = pd.DataFrame([
                {"titre": t, **{f"tag {i}": f"{tag} ({p:.0%})" for i, (tag, p) in enumerate(tags, start=1)}}
                for t, tags in zip(titles, results)
            ])
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.download_button("Télécharger en CSV", table.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")
