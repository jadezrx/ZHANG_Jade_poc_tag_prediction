"""Script d'entraînement reproductible.

Depuis la racine du projet :
    python -m src.train ml       # modèle ML (TF-IDF + régression logistique), environ 1 min
    python -m src.train bert     # modèle DL (BERT), environ 1 h sur CPU, reprend depuis les checkpoints
    python -m src.train all

Les modèles sont enregistrés dans models/tags_tfidf/ et models/tags_bert/ (le fichier du modèle, et les
labels, métriques et données dans leur metadata.json). Pour relancer BERT de zéro : supprimer models/checkpoints/.

Pour un autre dataset ou une autre config, voir `python train.py` (src/trainer.py), qui réutilise
`make_ml_pipeline` et `slim`.
"""
import argparse
import random
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.data import load_dataset
from src.evaluation import classification_metrics
from src.metadata import TrainedOn, read_metadata, write_metadata

# scikit-learn 1.6 passe une option `iprint` que les versions récentes de scipy ne connaissent plus : sans effet
warnings.filterwarnings("ignore", message="Unknown solver options")


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def evaluate(y_true, scores) -> dict:
    """F1 macro, accuracy et top-3 accuracy à partir d'une matrice de scores (n_titres x TOP_K)."""
    return classification_metrics(y_true, scores)


def _round(metrics: dict) -> dict:
    return {k: round(float(v), 4) for k, v in metrics.items()}


# ---------------------------------------------------------------- modèle ML

def make_ml_pipeline(C: float) -> Pipeline:
    """TF-IDF mots (uni + bigrammes) + TF-IDF caractères (2 à 5), puis régression logistique."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=r"(?u)[\w#+.]+",
                                 sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5),
                                 sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def train_ml(train_df, val_df) -> Pipeline:
    """Entraîne une régression logistique par valeur de C et garde la meilleure en F1 macro de validation."""
    best_pipe, best_f1 = None, -1.0
    for C in config.ML_C_GRID:
        pipe = make_ml_pipeline(C).fit(train_df.title, train_df.label)
        metrics = evaluate(val_df.label, pipe.predict_proba(val_df.title))
        print(f"  logreg C={C}: val {_round(metrics)}")
        if metrics["f1_macro"] > best_f1:
            best_pipe, best_f1 = pipe, metrics["f1_macro"]
    print(f"  => C retenu : {best_pipe.named_steps['clf'].C}")
    return slim(best_pipe)


def slim(pipe: Pipeline) -> Pipeline:
    """Vide `stop_words_` des TF-IDF : la liste des n-grammes écartés (min_df) ne sert pas à prédire,
    mais elle grossit beaucoup le fichier .joblib quand les données augmentent."""
    for _, vec in pipe.named_steps["features"].transformer_list:
        if hasattr(vec, "stop_words_"):
            vec.stop_words_ = None
    return pipe


# ---------------------------------------------------------------- modèle DL

def train_bert(train_df, val_df, top_tags: list[str], ckpt_dir: Path, base: str = config.BERT_BASE,
               max_length: int = config.MAX_LEN, epochs: int = config.EPOCHS, lr: float = config.LR,
               batch_size: int = config.BATCH_SIZE, patience: int = config.PATIENCE):
    """Fine-tuning d'un modèle Hugging Face (BERT par défaut) avec checkpoints : last.pt à chaque epoch,
    best.pt quand le F1 val s'améliore.

    `train_df` / `val_df` : colonnes `title` (texte) et `label` (indice dans `top_tags`). `base` : nom du modèle
    pré-entraîné (bert-base-uncased, sentence-transformers/all-MiniLM-L6-v2...) ; les valeurs par défaut sont
    celles du notebook. Si ckpt_dir/last.pt existe, l'entraînement reprend là où il s'était arrêté.
    Renvoie (modèle rechargé depuis best.pt, en mode évaluation, tokenizer).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device : {device}")
    tokenizer = AutoTokenizer.from_pretrained(base)

    def make_loader(frame, shuffle):
        enc = tokenizer(frame.title.tolist(), truncation=True, max_length=max_length,
                        padding="max_length", return_tensors="pt")
        ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(frame.label.values))
        g = torch.Generator().manual_seed(config.SEED)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)

    @torch.no_grad()
    def predict_probas(loader):
        model.eval()
        out = []
        for ids, mask, _ in loader:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            out.append(torch.softmax(logits, dim=-1).cpu())
        return torch.cat(out).numpy()

    train_loader, val_loader = make_loader(train_df, True), make_loader(val_df, False)

    set_seed()
    id2label = dict(enumerate(top_tags))
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(top_tags), id2label=id2label,
        label2id={t: i for i, t in id2label.items()}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    class_w = compute_class_weight("balanced", classes=np.arange(len(top_tags)), y=train_df.label)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_w, dtype=torch.float).to(device))

    state = {"best_f1": -1.0, "bad_epochs": 0, "history": []}
    start_epoch = 1
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path, epoch):
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), **state}, path)

    if (ckpt_dir / "last.pt").exists():
        ckpt = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state = {k: ckpt[k] for k in state}
        start_epoch = ckpt["epoch"] + 1
        print(f"  Reprise à l'epoch {start_epoch} (best f1 = {state['best_f1']:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        if state["bad_epochs"] >= patience:   # arrêt précoce déjà atteint avant la coupure
            break
        model.train()
        t0, running = time.time(), 0.0
        for ids, mask, y in train_loader:
            optimizer.zero_grad()
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
        val_metrics = evaluate(val_df.label, predict_probas(val_loader))
        state["history"].append({"epoch": epoch, "train_loss": running / len(train_loader), **val_metrics})
        print(f"  epoch {epoch} | loss {running / len(train_loader):.4f} | val f1_macro {val_metrics['f1_macro']:.4f} "
              f"| val acc {val_metrics['accuracy']:.4f} | {time.time() - t0:.0f}s")

        if val_metrics["f1_macro"] > state["best_f1"]:
            state["best_f1"], state["bad_epochs"] = val_metrics["f1_macro"], 0
            save_checkpoint(ckpt_dir / "best.pt", epoch)
            print("    -> nouveau meilleur modèle, best.pt sauvegardé")
        else:
            state["bad_epochs"] += 1
        save_checkpoint(ckpt_dir / "last.pt", epoch)
        if state["bad_epochs"] >= patience:
            print("  arrêt précoce")
            break

    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)["model"])
    return model.eval(), tokenizer


def bert_probas(model, tokenizer, titles: list[str], max_length: int = config.MAX_LEN) -> np.ndarray:
    import torch
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(titles), config.BATCH_SIZE):
            enc = tokenizer(titles[i:i + config.BATCH_SIZE], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits, dim=-1).cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- point d'entrée

def update_metadata(model_dir: Path, labels: list[str], metrics: dict, train_df, val_df, test_df) -> None:
    """Met à jour le metadata.json existant du modèle : labels, métriques, données. La version ne change pas."""
    meta = read_metadata(model_dir)
    meta = meta.model_copy(update={
        "labels": labels,
        "metrics": {**meta.metrics, **_round(metrics)},
        "trained_on": TrainedOn(dataset=meta.trained_on.dataset, files=[config.DATA_PATH.name],
                                date=datetime.now(UTC).isoformat(timespec="seconds"),
                                n_train=len(train_df), n_val=len(val_df), n_test=len(test_df)),
    })
    write_metadata(model_dir, meta)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Réentraîne les modèles du notebook sur les données d'origine.")
    parser.add_argument("model", choices=["ml", "bert", "all"], help="modèle à entraîner")
    args = parser.parse_args(argv)

    set_seed()
    train_df, val_df, test_df, top_tags = load_dataset()
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | {len(top_tags)} tags")

    results = {}
    if args.model in ("ml", "all"):
        print("Modèle ML")
        ml_model = train_ml(train_df, val_df)
        joblib.dump(ml_model, config.ML_MODEL_DIR / config.ML_MODEL_FILE)
        results["ML"] = evaluate(test_df.label, ml_model.predict_proba(test_df.title))
        update_metadata(config.ML_MODEL_DIR, top_tags, results["ML"], train_df, val_df, test_df)
        print(f"  sauvegardé : {config.ML_MODEL_DIR}")

    if args.model in ("bert", "all"):
        print("Modèle BERT")
        model, tokenizer = train_bert(train_df, val_df, top_tags, config.CHECKPOINTS_DIR)
        model.save_pretrained(config.BERT_MODEL_DIR)
        tokenizer.save_pretrained(config.BERT_MODEL_DIR)
        results["BERT"] = evaluate(test_df.label, bert_probas(model, tokenizer, test_df.title.tolist()))
        update_metadata(config.BERT_MODEL_DIR, top_tags, results["BERT"], train_df, val_df, test_df)
        print(f"  sauvegardé : {config.BERT_MODEL_DIR}")

    print("\nRésultats sur le jeu de test :")
    print(pd.DataFrame(results).T.round(4))


if __name__ == "__main__":
    main()
