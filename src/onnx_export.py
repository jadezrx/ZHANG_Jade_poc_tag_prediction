"""Export d'un classifieur Hugging Face fine-tuné en ONNX, quantification int8 et tokenizer autonome.

Utilisé à l'entraînement seulement (torch, transformers, onnx) : le modèle exporté est servi par
`OnnxTextPredictor` (src/predictors.py) avec onnxruntime et tokenizers, sans torch ni transformers.

Fichiers produits dans le dossier du modèle :
    model.onnx        graphe ONNX (opset 17), entrées input_ids / attention_mask (axes batch et séquence
                      dynamiques), sortie logits ; la liste des labels est dans ses métadonnées (clé `labels`)
    tokenizer.json    tokenizer « fast » de Hugging Face, troncature et padding déjà réglés
"""
import json
import warnings
from pathlib import Path

import numpy as np

OPSET = 17
INPUT_NAMES = ["input_ids", "attention_mask"]
LABELS_KEY = "labels"               # métadonnée du fichier ONNX : labels dans l'ordre des sorties (JSON)


def export_onnx(model, tokenizer, path: Path, max_length: int) -> None:
    """Exporte `model` (AutoModelForSequenceClassification) : logits = f(input_ids, attention_mask)."""
    import torch

    class Logits(torch.nn.Module):
        """Ne garde que les logits : la sortie de transformers est un objet, ONNX veut des tenseurs."""
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    model = model.cpu().eval()
    # Exemple avec du padding : sans zéros dans le masque, le traçage pourrait le considérer comme inutile
    sample = tokenizer(["How to parse JSON in Python?", "SQL"], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt")
    dynamic = {0: "batch", 1: "sequence"}
    # Exporteur TorchScript (dynamo=False) : suffisant pour un encodeur BERT, sans dépendance onnxscript.
    # Ses avertissements (traçage, exporteur déprécié) sont connus : l'export est vérifié en comparant à torch.
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Logits(model), (sample["input_ids"], sample["attention_mask"]), str(path),
                          input_names=INPUT_NAMES, output_names=["logits"], opset_version=OPSET,
                          dynamic_axes={"input_ids": dynamic, "attention_mask": dynamic, "logits": {0: "batch"}},
                          dynamo=False)
    model.eval()                    # l'export remet le mode d'origine : on s'assure de rester sans dropout


def quantize_int8(src: Path, dst: Path) -> None:
    """Quantification dynamique : poids en int8, activations quantifiées à la volée (pas de données de calibration).

    `per_channel` : une échelle par colonne de poids plutôt qu'une par matrice ; même taille, et beaucoup moins
    de prédictions changées par rapport au fp32 (mesuré : 3 % au lieu de 7 % sur un modèle peu entraîné).
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True)


def set_labels(path: Path, labels: list[str]) -> None:
    """Écrit les labels dans les métadonnées du fichier ONNX : le prédicteur vérifie qu'ils sont ceux de
    metadata.json, dans le même ordre (sinon les probabilités seraient attribuées aux mauvais tags)."""
    import onnx
    model = onnx.load(str(path))
    del model.metadata_props[:]
    model.metadata_props.add(key=LABELS_KEY, value=json.dumps(labels, ensure_ascii=False))
    onnx.save(model, str(path))


def save_tokenizer(tokenizer, path: Path, max_length: int) -> None:
    """Sauvegarde le tokenizer rapide (bibliothèque tokenizers) avec troncature et padding réglés."""
    backend = tokenizer.backend_tokenizer
    backend.enable_truncation(max_length=max_length)
    backend.enable_padding(pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
    backend.save(str(path))


def torch_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    """Logits du modèle torch (référence pour vérifier l'export)."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True,
                            return_tensors="pt")
            out.append(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy())
    return np.concatenate(out)


def onnx_logits(path: Path, tokenizer, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    """Logits d'un fichier ONNX, avec le même tokenizer que torch (pour comparer les deux)."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True,
                        return_tensors="np")
        out.append(session.run(None, {name: enc[name].astype(np.int64) for name in INPUT_NAMES})[0])
    return np.concatenate(out)


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 1)
