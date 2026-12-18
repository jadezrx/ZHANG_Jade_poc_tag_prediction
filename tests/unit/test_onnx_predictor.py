# White box : prédicteur ONNX (onnxruntime + tokenizers) sur un petit modèle construit dans le test, et export
# torch -> ONNX (src/onnx_export.py) d'un petit BERT aléatoire. Sautés si les bibliothèques sont absentes.
"""OnnxTextPredictor : probabilités dans l'ordre des labels, padding et troncature, contrôles au chargement."""
import json

import numpy as np
import pytest

from src.metadata import ModelMetadata, write_metadata
from src.predictors import OnnxTextPredictor, create_predictor, softmax

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

LABELS = ["python", "java", "sql"]
VOCAB = {"[PAD]": 0, "[UNK]": 1, "python": 2, "java": 3, "sql": 4}


def write_tokenizer(path):
    """Tokenizer mot à mot (minuscules, espaces) : un mot connu = un token."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))                         # sans padding : le prédicteur doit le régler lui-même


def write_onnx(path, n_labels=3, labels_prop=None):
    """logits = somme, sur les tokens non masqués, d'une ligne par token : "python" vote pour le label 0, etc."""
    from onnx import TensorProto, helper, numpy_helper
    table = np.zeros((len(VOCAB), n_labels), dtype=np.float32)
    for word, row in VOCAB.items():
        if word in LABELS and LABELS.index(word) < n_labels:
            table[row, LABELS.index(word)] = 2.0
    nodes = [
        helper.make_node("Gather", ["table", "input_ids"], ["votes"]),                  # (batch, seq, labels)
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask_f", "axis2"], ["mask3"]),                 # (batch, seq, 1)
        helper.make_node("Mul", ["votes", "mask3"], ["kept"]),
        helper.make_node("ReduceSum", ["kept", "axis1"], ["logits"], keepdims=0),      # (batch, labels)
    ]
    graph = helper.make_graph(
        nodes, "votes",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", n_labels])],
        initializer=[numpy_helper.from_array(table, "table"),
                     numpy_helper.from_array(np.array([2], dtype=np.int64), "axis2"),
                     numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if labels_prop is not None:
        model.metadata_props.add(key="labels", value=json.dumps(labels_prop))
    onnx.save(model, str(path))


def make_model_dir(tmp_path, labels=LABELS, max_length=4, **onnx_kwargs):
    model_dir = tmp_path / "onnx_model"
    model_dir.mkdir()
    write_onnx(model_dir / "model.onnx", **onnx_kwargs)
    write_tokenizer(model_dir / "tokenizer.json")
    meta = ModelMetadata.model_validate({
        "name": "onnx_model", "version": 1, "task": "text_classification", "framework": "onnx",
        "model_file": "model.onnx", "labels": labels, "trained_on": {"dataset": "d"},
        "preprocessing": {"max_length": max_length, "tokenizer": "tokenizer.json"},
        "input_schema": {"fields": [{"name": "title", "type": "text"}]}})
    write_metadata(model_dir, meta)
    return model_dir, meta


def loaded(model_dir, meta):
    predictor = create_predictor(model_dir, meta)
    predictor.load()
    return predictor


def test_factory_picks_onnx_predictor(tmp_path):
    model_dir, meta = make_model_dir(tmp_path)
    assert isinstance(create_predictor(model_dir, meta), OnnxTextPredictor)


def test_probabilities_follow_labels_order(tmp_path):
    predictor = loaded(*make_model_dir(tmp_path, labels_prop=LABELS))
    probas = predictor.predict_proba([{"title": "Python"}, {"title": "SQL join"}, {"title": "java JAVA"}])
    assert probas.shape == (3, 3) and np.allclose(probas.sum(axis=1), 1)
    assert list(probas.argmax(axis=1)) == [0, 2, 1]
    assert predictor.predict([{"title": "java"}], top_k=1) == [[("java", pytest.approx(probas[2].max(), abs=0.2))]]


def test_padding_does_not_change_a_prediction(tmp_path):
    # seul, "java" n'a pas de padding ; avec un titre plus long dans le même lot, il est complété par [PAD]
    predictor = loaded(*make_model_dir(tmp_path))
    alone = predictor.predict_proba([{"title": "java"}])
    batch = predictor.predict_proba([{"title": "java"}, {"title": "python sql sql"}])
    assert np.allclose(alone[0], batch[0])


def test_long_titles_are_truncated_to_max_length(tmp_path):
    # 4 tokens gardés : 3 "java" et 1 "python" ; les 5 "python" suivants sont coupés
    predictor = loaded(*make_model_dir(tmp_path, max_length=4))
    probas = predictor.predict_proba([{"title": "java java java " + "python " * 6}])
    assert probas.argmax() == LABELS.index("java")


def test_labels_stored_in_onnx_must_match_metadata(tmp_path):
    model_dir, meta = make_model_dir(tmp_path, labels_prop=list(reversed(LABELS)))
    with pytest.raises(ValueError, match="pas dans le même ordre"):
        loaded(model_dir, meta)


def test_number_of_outputs_must_match_labels(tmp_path):
    model_dir, meta = make_model_dir(tmp_path, labels=[*LABELS, "c#"])
    with pytest.raises(ValueError, match="3 sorties"):
        loaded(model_dir, meta)


def test_softmax_is_stable():
    probas = softmax(np.array([[1000.0, 1000.0], [0.0, -1000.0]]))
    assert np.allclose(probas, [[0.5, 0.5], [1.0, 0.0]])


# ---------------------------------------------------------------- export torch -> ONNX (entraînement)

def test_export_matches_torch_then_served_without_torch(tmp_path):
    # Petit BERT aléatoire : l'export, le tokenizer autonome et la quantification donnent un dossier de modèle
    # que le prédicteur ONNX sert avec les mêmes probabilités que torch.
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from src import onnx_export as ox

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "how", "to", "parse", "json",
                                "in", "python", "sql", "join"]), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    torch.manual_seed(0)
    model = transformers.BertForSequenceClassification(transformers.BertConfig(
        vocab_size=13, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, num_labels=3)).eval()

    model_dir = tmp_path / "exported"
    model_dir.mkdir()
    ox.export_onnx(model, tokenizer, model_dir / "fp32.onnx", max_length=8)
    ox.quantize_int8(model_dir / "fp32.onnx", model_dir / "model.onnx")
    ox.set_labels(model_dir / "fp32.onnx", LABELS)
    ox.save_tokenizer(tokenizer, model_dir / "tokenizer.json", max_length=8)

    texts = ["how to parse json in python", "sql join", "python"]
    reference = softmax(ox.torch_logits(model, tokenizer, texts, max_length=8))
    meta = ModelMetadata.model_validate({
        "name": "exported", "version": 1, "task": "text_classification", "framework": "onnx",
        "model_file": "fp32.onnx", "labels": LABELS, "trained_on": {"dataset": "d"},
        "preprocessing": {"max_length": 8, "tokenizer": "tokenizer.json"},
        "input_schema": {"fields": [{"name": "title", "type": "text"}]}})
    probas = loaded(model_dir, meta).predict_proba([{"title": t} for t in texts])
    assert np.abs(probas - reference).max() < 1e-4
    int8 = loaded(model_dir, meta.model_copy(update={"model_file": "model.onnx"}))
    assert np.abs(int8.predict_proba([{"title": t} for t in texts]) - reference).max() < 0.05
