"""Génère data/examples/churn.csv : un petit dataset tabulaire synthétique (600 clients), reproductible.

    python data/examples/make_churn.py

La résiliation dépend surtout de l'ancienneté, du support et de l'engagement : un modèle peut l'apprendre,
sans que ce soit trivial (une part de hasard).
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
forfait = rng.choice(["essentiel", "standard", "premium"], n, p=[0.45, 0.35, 0.2])
anciennete = rng.integers(1, 73, n)
appels = rng.poisson(1.5, n)
engagement = rng.random(n) < 0.4
facture = np.round(np.select([forfait == "essentiel", forfait == "standard"], [19.9, 34.9], 54.9)
                   + rng.normal(0, 4, n), 2)
score = 1.2 - 0.05 * anciennete + 0.7 * appels - 1.8 * engagement + 0.6 * (forfait == "premium")
resilie = np.where(rng.random(n) < 1 / (1 + np.exp(-score)), "oui", "non")

pd.DataFrame({"client_id": np.arange(1, n + 1), "anciennete_mois": anciennete, "forfait": forfait,
              "facture_mensuelle": facture, "appels_support": appels, "engagement": engagement,
              "resilie": resilie}).to_csv(Path(__file__).with_name("churn.csv"), index=False, lineterminator="\n")
