"""Application Streamlit générique : une interface pour n'importe quel modèle servi par l'API de prédiction.

L'app ne connaît aucun modèle. Tout ce qu'elle affiche vient de l'API (seule source de vérité) :
    GET /health                   environnement (dev, preprod, prod), commit, limite d'entrées par requête
    GET /models                   la liste des modèles (sélecteur), le modèle par défaut présélectionné
    GET /models/{name}            nom, description, version, métriques, données d'entraînement, champs d'entrée
    POST /models/{name}/predict   la prédiction
Le formulaire est généré depuis `input_schema` (app/form.py). Le thème « nuit étoilée » est dans app/theme.py.

Lancer depuis la racine du projet, avec l'API démarrée (uvicorn api.main:app) :
    API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py

Les réponses de l'API sont gardées 60 s en cache (bouton « Rafraîchir » pour les relire tout de suite) :
un modèle ajouté (POST /reload) ou un redéploiement de l'API se voit donc en moins d'une minute.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit n'ajoute que le dossier app/ au chemin d'import : on ajoute la racine pour importer le paquet app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import form, theme  # noqa: E402
from app.api_client import ApiClient, ApiError  # noqa: E402

CACHE_TTL = 60      # secondes

st.set_page_config(page_title="Prédiction", page_icon="✨")
st.html(theme.CSS)
with st.container(key="decor"):       # le ciel : fixé derrière la page, hors du flux
    st.markdown(theme.NIGHT_SKY, unsafe_allow_html=True)

API_URL = (os.environ.get("API_URL") or "").strip()
if not API_URL:
    st.error("La variable d'environnement API_URL n'est pas définie : l'app ne sait pas où trouver l'API de "
             "prédiction. Exemple : API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py")
    st.stop()


# ---------------------------------------------------------------- lectures de l'API, en cache CACHE_TTL secondes
# Une exception n'est pas mise en cache : une API qui se réveille est relue au rerun suivant.

@st.cache_data(ttl=CACHE_TTL, show_spinner="Connexion à l'API (son réveil peut prendre jusqu'à 1 min)…")
def get_health(api_url: str) -> dict:
    return ApiClient(api_url).health()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_models(api_url: str) -> list[dict]:
    return ApiClient(api_url).models()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def get_model(api_url: str, name: str) -> dict:
    return ApiClient(api_url).model(name)


def predict(name: str, instances: list[dict]) -> list[list[tuple[str, float]]] | None:
    """Pour chaque entrée, les classes proposées (label, proba). Erreur de l'API : message affiché, None."""
    try:
        predictions = ApiClient(API_URL).predict(name, instances)
    except ApiError as exc:
        st.error(f"L'API a refusé la requête ({exc.status}) :\n\n{exc}")
        return None
    except Exception as exc:     # réseau, délai dépassé
        st.error(f"L'API ne répond pas ({API_URL}). Réessaie dans une minute.")
        st.caption(f"Détail : {exc}")
        return None
    return [[(t["label"], t["proba"]) for t in p["top"]] for p in predictions]


try:
    health = get_health(API_URL)
    catalog = get_models(API_URL)
except Exception as exc:     # API injoignable, en erreur, ou d'une version sans ces routes
    st.error(f"L'API de prédiction ne répond pas correctement ({API_URL}). Réessaie dans une minute.")
    st.caption(f"Détail : {exc}")
    st.button("Réessayer", on_click=st.cache_data.clear)
    st.stop()

# ---------------------------------------------------------------- barre latérale : environnement et modèle
with st.sidebar:
    st.markdown(theme.env_badge_html(health["env"], health.get("commit")), unsafe_allow_html=True)
    if not catalog:
        st.button("Rafraîchir", on_click=st.cache_data.clear, icon="🔄", key="refresh")
if not catalog:
    st.warning("L'API ne sert aucun modèle pour l'instant.")
    for name, reason in health.get("errors", {}).items():
        st.caption(f"{name} : {reason}")
    st.stop()

by_name = {m["name"]: m for m in catalog}
default = next((i for i, m in enumerate(catalog) if m.get("is_default")), 0)

with st.sidebar:
    name = st.selectbox("Modèle", list(by_name), index=default, key="model",
                        format_func=lambda n: by_name[n].get("display_name") or n)

try:
    meta = get_model(API_URL, name)
except Exception as exc:
    st.error(f"Impossible de lire la description du modèle {name}.")
    st.caption(f"Détail : {exc}")
    st.stop()

title = meta.get("display_name") or meta["name"]
st.set_page_config(page_title=title)

with st.sidebar:
    trained = meta["trained_on"]
    facts = [f"Version {meta['version']}", f"données : {trained['dataset']}"]
    if trained.get("date"):
        facts.append(f"entraîné le {trained['date'][:10]}")
    if trained.get("n_train"):
        facts.append(f"{trained['n_train']:,} exemples d'entraînement".replace(",", " "))
    st.caption(" · ".join(facts))
    if meta["metrics"]:
        st.markdown(theme.tiles_html(meta["metrics"]), unsafe_allow_html=True)
        if trained.get("n_test"):
            st.caption(f"Scores mesurés sur le jeu de test ({trained['n_test']:,} exemples).".replace(",", " "))
    with st.expander(f"Les {len(meta['labels'])} classes"):
        st.write(", ".join(f"`{label}`" for label in meta["labels"]))
    if health.get("errors"):
        with st.expander(f"Modèles non chargés ({len(health['errors'])})"):
            for bad, reason in health["errors"].items():
                st.caption(f"{bad} : {reason}")
    st.markdown(theme.api_link_html(API_URL), unsafe_allow_html=True)
    st.button("Rafraîchir", on_click=st.cache_data.clear, icon="🔄", key="refresh",
              help=f"Relire l'API maintenant (sinon toutes les {CACHE_TTL} s)")

# ---------------------------------------------------------------- page principale
st.markdown(theme.header_html(title, meta.get("description", "")), unsafe_allow_html=True)

specs = form.widgets_for(meta["input_schema"])
form_key = f"form_{name}"           # une clé par modèle : changer de modèle ne mélange pas les saisies
max_instances = health.get("max_instances", 1)


def next_replay() -> int:
    """Numéro du résultat affiché : sert à relancer les animations à chaque nouveau résultat."""
    st.session_state.replay = st.session_state.get("replay", 0) + 1
    return st.session_state.replay


def use_example(field: str, example) -> None:
    """Une pastille remplit le champ et lance la prédiction."""
    st.session_state[form.widget_key(form_key, field)] = example
    st.session_state.pending = {field: example}


def single_entry() -> None:
    values = form.render_form(specs, form_key)
    if form.single_text(specs) and specs[0].examples:
        field = specs[0].name
        with st.container(key="chips", horizontal=True, horizontal_alignment="center"):
            for i, example in enumerate(specs[0].examples):
                st.button(str(example), key=f"example_{i}", on_click=use_example, args=(field, example))
    if values is None:
        values = st.session_state.pop("pending", None)
    if values is None:
        return
    instance, missing = form.to_instance(specs, values)
    if missing:
        st.warning("À remplir : " + ", ".join(missing))
        return
    results = predict(name, [instance])
    if results:
        st.markdown(theme.cards_html(results[0], replay=next_replay()), unsafe_allow_html=True)


def many_entries() -> None:
    """Un seul champ texte : un texte par ligne, ou un CSV avec une colonne du nom du champ."""
    spec = specs[0]
    st.markdown(f'<p class="hint">Un texte par ligne, ou un fichier CSV avec une colonne <code>{spec.name}</code> '
                f"(jusqu'à {max_instances} lignes).</p>", unsafe_allow_html=True)
    text = st.text_area(spec.label, height=130, label_visibility="collapsed",
                        placeholder="\n".join(str(e) for e in spec.examples[:2]))
    uploaded = st.file_uploader("ou un fichier CSV", type="csv")
    with st.container(key="batch_go"):
        run = st.button("Prédire tout", type="primary", key="predict_all")
    if not run:
        return
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        if spec.name not in frame.columns:
            st.error(f"Le CSV doit contenir une colonne `{spec.name}`.")
            return
        lines = frame[spec.name].dropna().astype(str).tolist()
    else:
        lines = text.splitlines()
    max_chars = spec.options.get("max_chars")
    inputs = [line.strip()[:max_chars] for line in lines if line.strip()]
    if not inputs:
        st.warning("Aucun texte à prédire.")
        return
    if len(inputs) > max_instances:
        st.error(f"{len(inputs)} lignes : le maximum est {max_instances}.")
        return
    results = predict(name, [{spec.name: t} for t in inputs])
    if not results:
        return
    st.markdown(theme.table_html(spec.name, inputs, results, replay=next_replay()), unsafe_allow_html=True)
    table = pd.DataFrame([
        {spec.name: t, **{f"choix {i}": f"{label} ({p:.0%})" for i, (label, p) in enumerate(top, start=1)}}
        for t, top in zip(inputs, results, strict=True)
    ])
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.download_button("Télécharger en CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name="predictions.csv", mime="text/csv")


if form.single_text(specs) and max_instances > 1:
    one, many = st.tabs(["Une entrée", "Plusieurs entrées"])
    with one:
        single_entry()
    with many:
        many_entries()
else:
    single_entry()
