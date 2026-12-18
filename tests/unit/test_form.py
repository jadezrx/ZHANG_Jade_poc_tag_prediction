# White box : la traduction input_schema -> widgets (app/form.py), sans lancer Streamlit.
"""Chaque type de champ donne le bon widget, avec ses bornes, ses choix et ses exemples."""
import base64

import pytest

from app.form import TEXT_INPUT_MAX, WidgetSpec, single_text, to_instance, widgets_for


def one(field: dict) -> WidgetSpec:
    [spec] = widgets_for({"fields": [field]})
    return spec


def test_short_text_is_text_input():
    spec = one({"name": "q", "type": "text", "label": "Question", "description": "aide",
                "max_length": TEXT_INPUT_MAX, "examples": ["a", "b"]})
    assert spec.widget == "text_input"
    assert (spec.label, spec.help) == ("Question", "aide")
    assert spec.options["max_chars"] == TEXT_INPUT_MAX
    assert spec.options["placeholder"] == "a"
    assert spec.examples == ["a", "b"]


@pytest.mark.parametrize("max_length", [TEXT_INPUT_MAX + 1, None])
def test_long_or_unbounded_text_is_text_area(max_length):
    spec = one({"name": "q", "type": "text", "max_length": max_length})
    assert spec.widget == "text_area"
    assert spec.label == "q"                        # pas de label : le nom du champ
    assert spec.options["placeholder"] is None


def test_number_bounds():
    spec = one({"name": "x", "type": "number", "minimum": 0, "maximum": 100})
    assert spec.widget == "number_input"
    assert spec.options == {"min_value": 0.0, "max_value": 100.0, "value": 0.0}
    assert all(isinstance(v, float) for v in spec.options.values())     # Streamlit refuse de mélanger int et float


def test_integer_step_and_default():
    spec = one({"name": "n", "type": "integer", "minimum": 1, "maximum": 10, "default": 4})
    assert spec.options == {"min_value": 1, "max_value": 10, "value": 4, "step": 1}


def test_optional_number_starts_empty():
    assert one({"name": "x", "type": "number", "required": False}).options["value"] is None


def test_category_is_selectbox():
    spec = one({"name": "c", "type": "category", "choices": ["rouge", "bleu"], "default": "bleu"})
    assert spec.widget == "selectbox"
    assert spec.options == {"options": ["rouge", "bleu"], "index": 1}
    assert one({"name": "c", "type": "category", "choices": ["a", "b"]}).options["index"] == 0
    assert one({"name": "c", "type": "category", "choices": ["a", "b"], "required": False}).options["index"] is None


def test_boolean_is_checkbox():
    assert one({"name": "b", "type": "boolean"}).widget == "checkbox"
    assert one({"name": "b", "type": "boolean", "default": True}).options == {"value": True}


def test_image_is_file_uploader():
    spec = one({"name": "img", "type": "image"})
    assert spec.widget == "file_uploader"
    assert spec.options["type"] == ["png", "jpg", "jpeg"]


def test_fields_keep_their_order():
    specs = widgets_for({"fields": [{"name": "b", "type": "boolean"}, {"name": "a", "type": "text"}]})
    assert [s.name for s in specs] == ["b", "a"]


def test_single_text():
    assert single_text(widgets_for({"fields": [{"name": "t", "type": "text"}]}))
    assert not single_text(widgets_for({"fields": [{"name": "t", "type": "text"}, {"name": "b", "type": "boolean"}]}))
    assert not single_text(widgets_for({"fields": [{"name": "x", "type": "number"}]}))


def test_to_instance_cleans_and_encodes():
    specs = widgets_for({"fields": [
        {"name": "t", "type": "text"},
        {"name": "img", "type": "image"},
        {"name": "opt", "type": "number", "required": False},
        {"name": "c", "type": "category", "choices": ["a"]},
    ]})
    instance, missing = to_instance(specs, {"t": "  bonjour ", "img": b"\x89PNG", "opt": None, "c": "a"})
    assert instance == {"t": "bonjour", "img": base64.b64encode(b"\x89PNG").decode(), "c": "a"}
    assert missing == []


def test_to_instance_reports_missing_required():
    specs = widgets_for({"fields": [{"name": "t", "type": "text", "label": "Titre"}, {"name": "img", "type": "image"}]})
    instance, missing = to_instance(specs, {"t": "   ", "img": None})
    assert instance == {}
    assert missing == ["Titre", "img"]


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        widgets_for({"fields": [{"name": "x", "type": "audio"}]})
