"""Le formulaire de l'app, généré depuis l'`input_schema` d'un modèle (renvoyé par GET /models/{name}).

Deux étapes séparées :
- `widgets_for(schema)` traduit chaque champ en `WidgetSpec` (quel widget Streamlit, avec quels arguments) :
  fonction pure, testée sans Streamlit ;
- `render_form(specs, key)` affiche les widgets et renvoie les valeurs saisies.
Puis `to_instance(specs, values)` prépare l'entrée à envoyer à l'API (textes nettoyés, images en base64).
"""
import base64
from dataclasses import dataclass, field
from typing import Any

TEXT_INPUT_MAX = 200                    # un texte plus long (ou sans limite) a une zone de texte sur plusieurs lignes
IMAGE_TYPES = ["png", "jpg", "jpeg"]


@dataclass(frozen=True)
class WidgetSpec:
    """Un champ d'entrée traduit en widget : `widget` est le nom de la fonction Streamlit (st.text_input...)."""
    name: str                           # nom du champ dans l'entrée envoyée à l'API
    type: str                           # type du champ dans input_schema : text, number, image...
    widget: str
    label: str
    help: str | None = None
    required: bool = True
    options: dict[str, Any] = field(default_factory=dict)   # arguments propres au widget
    examples: list[Any] = field(default_factory=list)


def _number_options(f: dict) -> dict:
    integer = f["type"] == "integer"
    cast = int if integer else float
    low, high, default = f.get("minimum"), f.get("maximum"), f.get("default")
    options = {"min_value": None if low is None else cast(low), "max_value": None if high is None else cast(high)}
    if default is not None:
        value = cast(default)
    elif f.get("required", True):       # un champ obligatoire part d'une valeur valide
        value = cast(low) if low is not None else cast(0)
        if high is not None and value > high:
            value = cast(high)
    else:
        value = None                    # champ facultatif : vide
    options["value"] = value
    if integer:
        options["step"] = 1
    return options


def _spec(f: dict) -> WidgetSpec:
    kind, required = f["type"], f.get("required", True)
    common = {"name": f["name"], "type": kind, "label": f.get("label") or f["name"], "help": f.get("description"),
              "required": required, "examples": list(f.get("examples") or [])}
    if kind == "text":
        max_length = f.get("max_length")
        widget = "text_input" if max_length is not None and max_length <= TEXT_INPUT_MAX else "text_area"
        placeholder = str(common["examples"][0]) if common["examples"] else None
        return WidgetSpec(widget=widget, options={"max_chars": max_length, "value": f.get("default") or "",
                                                  "placeholder": placeholder}, **common)
    if kind in ("number", "integer"):
        return WidgetSpec(widget="number_input", options=_number_options(f), **common)
    if kind == "category":
        choices = f["choices"]
        default = f.get("default")
        index = choices.index(default) if default in choices else (0 if required else None)
        return WidgetSpec(widget="selectbox", options={"options": choices, "index": index}, **common)
    if kind == "boolean":
        return WidgetSpec(widget="checkbox", options={"value": bool(f.get("default"))}, **common)
    if kind == "image":
        return WidgetSpec(widget="file_uploader", options={"type": IMAGE_TYPES}, **common)
    raise ValueError(f"type de champ inconnu : {kind}")


def widgets_for(schema: dict) -> list[WidgetSpec]:
    """Un widget par champ de `input_schema`, dans l'ordre des champs."""
    return [_spec(f) for f in schema["fields"]]


def single_text(specs: list[WidgetSpec]) -> bool:
    """Le modèle prend un seul texte : barre de recherche, exemples cliquables et mode « plusieurs entrées »."""
    return len(specs) == 1 and specs[0].type == "text"


def widget_key(form_key: str, name: str) -> str:
    """La clé Streamlit du widget d'un champ (pour lire ou remplir sa valeur dans st.session_state)."""
    return f"{form_key}__{name}"


def to_instance(specs: list[WidgetSpec], values: dict) -> tuple[dict, list[str]]:
    """L'entrée à envoyer à l'API, et les libellés des champs obligatoires laissés vides.

    Textes : espaces retirés ; images : contenu encodé en base64 ; champs facultatifs vides : omis.
    """
    instance, missing = {}, []
    for s in specs:
        value = values.get(s.name)
        if s.type == "text" and value is not None:
            value = str(value).strip() or None
        elif s.type == "image" and value is not None:
            data = value.getvalue() if hasattr(value, "getvalue") else value     # UploadedFile ou bytes
            value = base64.b64encode(data).decode("ascii")
        if value is None:
            if s.required:
                missing.append(s.label)
            continue
        instance[s.name] = value
    return instance, missing


# ---------------------------------------------------------------- affichage (seule partie qui dépend de Streamlit)

def render_form(specs: list[WidgetSpec], key: str) -> dict | None:
    """Affiche le formulaire ; renvoie {champ: valeur} quand on clique sur « Prédire », sinon None.

    Un seul champ texte : une barre de recherche (champ + bouton sur une ligne). Sinon : un widget par champ.
    """
    import streamlit as st

    if single_text(specs):
        s = specs[0]
        with st.container(key="search"):
            with st.form(key, border=False):
                col, go = st.columns([5, 1], vertical_alignment="center", gap="small")
                value = col.text_input(s.label, key=widget_key(key, s.name), help=s.help,
                                       max_chars=s.options.get("max_chars"),
                                       placeholder=s.options.get("placeholder") or s.label,
                                       label_visibility="collapsed")
                submitted = go.form_submit_button("Prédire", type="primary", width="stretch", key=f"{key}__go")
        return {s.name: value} if submitted else None

    with st.form(key):
        values = {s.name: getattr(st, s.widget)(s.label, key=widget_key(key, s.name), help=s.help, **s.options)
                  for s in specs}
        submitted = st.form_submit_button("Prédire", type="primary", key=f"{key}__go")
    return values if submitted else None
