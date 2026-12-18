"""Client de l'API de prédiction, utilisé par l'app Streamlit : une méthode par route.

Le client ne sait rien des modèles : il renvoie le JSON de l'API tel quel. Il est dans app/ (et non dans src/)
pour que l'image du Streamlit n'ait besoin que du dossier app/.
"""
from typing import Any

import requests

TIMEOUT = 90   # secondes : sur le plan gratuit de Render, l'API met jusqu'à ~1 min à se réveiller

# Session partagée : la connexion à l'API reste ouverte (keep-alive) d'une prédiction à l'autre. Sans elle, chaque
# appel rouvre une connexion TLS, ce qui coûte bien plus cher que la prédiction elle-même (mesuré entre la France et
# la preprod Render : environ 2 s au lieu de 190 ms).
_SESSION = requests.Session()


class ApiError(Exception):
    """L'API a répondu avec une erreur (4xx, 5xx). Le message est le `detail` de l'API, rendu lisible."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _location(loc: list) -> str:
    """("body", "instances", 0, "taille") -> "entrée 1, taille" ; ("body", "inputs", "taille") -> "taille"."""
    parts = [p for p in loc if p not in ("body", "inputs")]
    prefix = ""
    if len(parts) >= 2 and parts[0] == "instances" and isinstance(parts[1], int):
        prefix, parts = f"entrée {parts[1] + 1}", parts[2:]
    where = ".".join(str(p) for p in parts)
    return ", ".join(x for x in (prefix, where) if x)


def error_message(detail: Any) -> str:
    """Le `detail` d'une erreur FastAPI : une chaîne, ou une liste d'erreurs de validation (422)."""
    if isinstance(detail, list):
        lines = []
        for err in detail:
            where = _location(err.get("loc", [])) if isinstance(err, dict) else ""
            msg = err.get("msg", str(err)) if isinstance(err, dict) else str(err)
            lines.append(f"{where} : {msg}" if where else msg)
        return "\n".join(lines)
    return str(detail)


class ApiClient:
    def __init__(self, base_url: str, client=None):
        self.base_url = base_url.rstrip("/")
        self.client = client or _SESSION      # une session requests, ou un TestClient FastAPI dans les tests

    def _check(self, response) -> Any:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(response.status_code, error_message(detail))
        return response.json()

    def _get(self, path: str) -> Any:
        return self._check(self.client.get(f"{self.base_url}{path}", timeout=TIMEOUT))

    def health(self) -> dict:
        """État de l'API : environnement, modèles chargés et en erreur, limite d'entrées par requête."""
        return self._get("/health")

    def models(self) -> list[dict]:
        """Les modèles chargés (résumé), le modèle par défaut en premier."""
        return self._get("/models")

    def model(self, name: str) -> dict:
        """Toutes les métadonnées d'un modèle, dont `input_schema` et `labels`."""
        return self._get(f"/models/{name}")

    def predict(self, name: str, instances: list[dict]) -> list[dict]:
        """Une prédiction par entrée : {"label", "proba", "top": [{"label", "proba"}, ...]}."""
        response = self.client.post(f"{self.base_url}/models/{name}/predict",
                                    json={"instances": instances}, timeout=TIMEOUT)
        return self._check(response)["predictions"]
