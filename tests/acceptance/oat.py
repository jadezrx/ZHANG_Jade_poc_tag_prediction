# Black box : tests d'acceptation opérationnelle (OAT) d'une API déployée. Seulement requests + stdlib :
# rien du projet n'est importé, l'API n'est connue que par HTTP (comme le ferait l'exploitant).
"""Tests d'acceptation opérationnelle (OAT) d'une API de prédiction déployée.

    python tests/acceptance/oat.py https://tag-prediction-zhang-jade-preprod.onrender.com
    python tests/acceptance/oat.py http://localhost:8000 --expected-commit abc1234 --expected-env dev

OAT-1  disponibilité : /health répond 200 (attente du cold start, temps mesuré), bon commit et bon environnement
OAT-2  latence : p95 de N prédictions (après échauffement) sous le seuil
OAT-3  mémoire : memory_mb de /health sous le seuil (512 Mo sur Render gratuit), mesurée après la charge d'OAT-2
OAT-4  robustesse : entrées invalides -> 422, modèle inconnu -> 404, jamais d'erreur 500
OAT-5  porte qualité : la métrique de chaque modèle servi atteint son seuil (quality_gate de ses métadonnées,
       sinon --min-score sur f1_macro)

Affiche un tableau PASS/FAIL ; code de sortie 1 si un test échoue. Écrit aussi un résumé Markdown dans
$GITHUB_STEP_SUMMARY s'il est défini (GitHub Actions).
"""
import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass

import requests

TIMEOUT = 30                # secondes par requête


@dataclass
class Result:
    id: str
    name: str
    passed: bool
    detail: str


class Api:
    """Petit client HTTP : get/post sur un chemin relatif à l'URL de base.

    Une session garde la connexion ouverte (keep-alive), comme un navigateur : sans elle, chaque requête rouvre
    une connexion TLS (mesuré sur Render : environ 2 s par requête au lieu de 190 ms), et OAT-2 mesurerait la
    poignée de main TLS plutôt que l'API.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def get(self, path: str) -> requests.Response:
        return self.session.get(self.base_url + path, timeout=TIMEOUT)

    def post(self, path: str, **kwargs) -> requests.Response:
        return self.session.post(self.base_url + path, timeout=TIMEOUT, **kwargs)


# ---------------------------------------------------------------- entrées construites depuis input_schema

def example_instance(fields: list[dict]) -> dict | None:
    """Une entrée valide (premier exemple du champ, sinon valeur synthétique) ; None si impossible (image)."""
    instance = {}
    for f in fields:
        if f.get("examples"):
            instance[f["name"]] = f["examples"][0]
        elif f["type"] == "text":
            instance[f["name"]] = "x" * max(f.get("min_length") or 1, 1)
        elif f["type"] in ("number", "integer"):
            low = f["minimum"] if f.get("minimum") is not None else 0
            high = f["maximum"] if f.get("maximum") is not None else low + 1
            value = (low + high) / 2
            instance[f["name"]] = int(value) if f["type"] == "integer" else value
        elif f["type"] == "category":
            instance[f["name"]] = f["choices"][0]
        elif f["type"] == "boolean":
            instance[f["name"]] = True
        else:
            return None
    return instance


def invalid_bodies(fields: list[dict], valid: dict, max_instances: int) -> dict[str, dict]:
    """Corps de requête invalides, chacun avec sa raison : tous doivent être refusés en 422."""
    bodies = {
        "entrée vide": {"inputs": {}},
        "champ inconnu": {"inputs": {**valid, "champ_inconnu": 1}},
        "ni inputs ni instances": {},
        "inputs et instances": {"inputs": valid, "instances": [valid]},
        "trop d'entrées": {"instances": [valid] * (max_instances + 1)},
    }
    for f in fields:
        name = f["name"]
        if f["type"] == "text":
            bodies[f"{name} : texte vide"] = {"inputs": {**valid, name: "   "}}
            if f.get("max_length"):
                bodies[f"{name} : trop long"] = {"inputs": {**valid, name: "x" * (f["max_length"] + 1)}}
            bodies[f"{name} : mauvais type"] = {"inputs": {**valid, name: ["pas", "un", "texte"]}}
        elif f["type"] in ("number", "integer"):
            bodies[f"{name} : mauvais type"] = {"inputs": {**valid, name: "pas un nombre"}}
            if f.get("maximum") is not None:
                bodies[f"{name} : hors bornes"] = {"inputs": {**valid, name: f["maximum"] + 1000}}
        elif f["type"] == "category":
            bodies[f"{name} : choix inconnu"] = {"inputs": {**valid, name: "choix_inexistant"}}
    return bodies


# ---------------------------------------------------------------- tests

def oat1_health(api: Api, timeout: float, expected_commit: str | None, expected_env: str | None) -> Result:
    """/health répond 200 (temps du réveil mesuré) ; puis, si demandé, sert le commit attendu."""
    start = time.monotonic()
    deadline = start + timeout
    health, last = None, "aucune réponse"
    while time.monotonic() < deadline:
        try:
            response = api.get("/health")
            if response.status_code == 200:
                health = response.json()
                commit = health.get("commit") or ""
                if not expected_commit or (commit and (commit.startswith(expected_commit)
                                                       or expected_commit.startswith(commit))):
                    break
                last = f"commit servi {commit[:12] or 'inconnu'}, attendu {expected_commit[:12]}"
            else:
                last = f"HTTP {response.status_code}"
        except requests.RequestException as error:
            last = type(error).__name__
        health = None
        time.sleep(3)
    elapsed = time.monotonic() - start
    if health is None:
        return Result("OAT-1", "Disponibilité", False, f"pas prêt après {timeout:.0f} s ({last})")
    problems = []
    if health.get("status") != "ok":
        problems.append(f"status={health.get('status')}")
    if expected_env and health.get("env") != expected_env:
        problems.append(f"env={health.get('env')}, attendu {expected_env}")
    commit = (health.get("commit") or "inconnu")[:12]
    detail = f"200 en {elapsed:.1f} s, env={health.get('env')}, commit={commit}, modèles={health.get('models')}"
    if health.get("errors"):
        detail += f", en erreur (non bloquant)={list(health['errors'])}"
    if problems:
        detail += " ; " + ", ".join(problems)
    return Result("OAT-1", "Disponibilité", not problems, detail)


def oat2_latency(api: Api, model: dict, n: int, max_p95_ms: float) -> Result:
    """p50/p95 de `n` prédictions sur le modèle par défaut, après 5 requêtes d'échauffement."""
    instance = example_instance(model["input_schema"]["fields"])
    if instance is None:
        return Result("OAT-2", "Latence", False, f"{model['name']} : impossible de construire une entrée")
    path = f"/models/{model['name']}/predict"
    for _ in range(5):
        api.post(path, json={"inputs": instance})
    times, failures = [], 0
    for _ in range(n):
        start = time.perf_counter()
        response = api.post(path, json={"inputs": instance})
        times.append((time.perf_counter() - start) * 1000)
        failures += response.status_code != 200
    p50 = statistics.median(times)
    p95 = statistics.quantiles(times, n=20)[-1] if len(times) >= 2 else times[0]
    passed = failures == 0 and p95 < max_p95_ms
    detail = f"{model['name']}, {n} requêtes : p50 {p50:.0f} ms, p95 {p95:.0f} ms (seuil {max_p95_ms:.0f} ms)"
    if failures:
        detail += f", {failures} réponses non 200"
    return Result("OAT-2", "Latence", passed, detail)


def oat3_memory(api: Api, max_mb: float) -> Result:
    memory = api.get("/health").json().get("memory_mb")
    if memory is None:
        return Result("OAT-3", "Mémoire", False, "memory_mb non mesurable (API hors Linux ?)")
    return Result("OAT-3", "Mémoire", memory < max_mb, f"{memory:.0f} Mo après la charge (seuil {max_mb:.0f} Mo)")


def oat4_invalid_inputs(api: Api, models: list[dict], max_instances: int) -> Result:
    """Chaque entrée invalide de chaque modèle -> 422 ; modèle inconnu -> 404 ; jamais 5xx."""
    wrong = []
    checked = 0
    for model in models:
        fields = model["input_schema"]["fields"]
        valid = example_instance(fields)
        if valid is None:
            continue
        for reason, body in invalid_bodies(fields, valid, max_instances).items():
            status = api.post(f"/models/{model['name']}/predict", json=body).status_code
            checked += 1
            if status != 422:
                wrong.append(f"{model['name']} / {reason} -> {status}")
    for method, path in (("get", "/models/modele_inexistant"), ("post", "/models/modele_inexistant/predict")):
        response = api.get(path) if method == "get" else api.post(path, json={"inputs": {}})
        checked += 1
        if response.status_code != 404:
            wrong.append(f"{method.upper()} {path} -> {response.status_code}")
    detail = f"{checked - len(wrong)}/{checked} réponses attendues (422 ou 404)"
    if wrong:
        detail += " ; " + " ; ".join(wrong[:5]) + (" ..." if len(wrong) > 5 else "")
    return Result("OAT-4", "Entrées invalides", not wrong, detail)


def oat5_quality(models: list[dict], min_score: float) -> Result:
    """Métrique principale de chaque modèle ≥ seuil de sa quality_gate (sinon f1_macro ≥ min_score)."""
    lines, failed = [], []
    for model in models:
        gate = model.get("extra", {}).get("quality_gate") or {"metric": "f1_macro", "min_value": min_score}
        value = model.get("metrics", {}).get(gate["metric"])
        ok = value is not None and value >= gate["min_value"]
        shown = f"{value:.4f}" if value is not None else "absente"
        lines.append(f"{model['name']} {gate['metric']}={shown} (≥ {gate['min_value']})")
        if not ok:
            failed.append(model["name"])
    return Result("OAT-5", "Porte qualité", not failed, " ; ".join(lines))


# ---------------------------------------------------------------- rapport

def report(results: list[Result], base_url: str) -> str:
    """Tableau Markdown des résultats (affiché aussi dans GitHub Actions)."""
    lines = [f"### Tests d'acceptation opérationnelle : {base_url}", "",
             "| Test | Description | Résultat | Détail |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.id} | {r.name} | {'✅ PASS' if r.passed else '❌ FAIL'} | {r.detail} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url", help="URL de l'API, ex. https://tag-prediction-zhang-jade-preprod.onrender.com")
    parser.add_argument("--expected-commit", help="SHA (complet ou début) que /health doit renvoyer")
    parser.add_argument("--expected-env", help="environnement attendu dans /health (dev, preprod, prod)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="attente maximale de /health en s (défaut : 120, 900 avec --expected-commit)")
    parser.add_argument("--requests", type=int, default=50, help="nombre de prédictions mesurées (OAT-2)")
    parser.add_argument("--max-p95-ms", type=float, default=800, help="seuil du p95 de latence (OAT-2)")
    parser.add_argument("--max-memory-mb", type=float, default=450, help="seuil de mémoire (OAT-3)")
    parser.add_argument("--min-score", type=float, default=0.5,
                        help="seuil de f1_macro pour un modèle sans quality_gate dans ses métadonnées (OAT-5)")
    args = parser.parse_args(argv)
    # avec --expected-commit, on attend aussi la fin du build et du déploiement sur Render (plusieurs minutes)
    timeout = args.timeout or (900 if args.expected_commit else 120)

    api = Api(args.base_url)
    results = [oat1_health(api, timeout, args.expected_commit, args.expected_env)]
    if results[0].detail.startswith("pas prêt"):
        print(report(results, api.base_url))
        return 1
    try:
        health = api.get("/health").json()
        models = [api.get(f"/models/{m['name']}").json() for m in api.get("/models").json()]
        default = next((m for m in models if m["name"] == health["default_model"]), models[0])
        results += [oat2_latency(api, default, args.requests, args.max_p95_ms),
                    oat3_memory(api, args.max_memory_mb),
                    oat4_invalid_inputs(api, models, health["max_instances"]),
                    oat5_quality(models, args.min_score)]
    except (requests.RequestException, ValueError, KeyError, IndexError) as error:
        results.append(Result("OAT-x", "Exécution", False, f"{type(error).__name__} : {error}"))

    text = report(results, api.base_url)
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # accents et ✅ dans la console Windows
    sys.exit(main())
