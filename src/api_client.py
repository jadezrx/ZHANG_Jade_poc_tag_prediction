"""Client de l'API de prédiction : même interface que TagPredictor, mais la prédiction est faite par l'API.

Utilisé par l'app Streamlit quand la variable d'environnement API_URL est définie (déploiement sur Render).
"""
import requests

TIMEOUT = 90   # secondes : sur le plan gratuit de Render, l'API met jusqu'à ~1 min à se réveiller


class ApiPredictor:
    def __init__(self, base_url: str, model: str | None = None, client=requests):
        self.base_url = base_url.rstrip("/")
        self.model = model            # clé d'un modèle de /models ; None = le modèle par défaut de l'API
        self.client = client          # requests, ou un TestClient FastAPI dans les tests
        self._tags = None

    def models(self) -> list[dict]:
        """Les modèles proposés par l'API (clé, nom, famille, description, métriques de test)."""
        r = self.client.get(f"{self.base_url}/models", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    @property
    def tags(self) -> list[str]:
        if self._tags is None:
            r = self.client.get(f"{self.base_url}/tags", timeout=TIMEOUT)
            r.raise_for_status()
            self._tags = r.json()
        return self._tags

    def predict(self, titles: list[str], n: int = 3) -> list[list[tuple[str, float]]]:
        """Pour chaque titre, les n tags les plus probables (n <= 3 : l'API renvoie le top 3)."""
        body = {"titles": titles} if self.model is None else {"titles": titles, "model": self.model}
        r = self.client.post(f"{self.base_url}/predict/batch", json=body, timeout=TIMEOUT)
        r.raise_for_status()
        return [[(t["tag"], t["proba"]) for t in res["tags"][:n]] for res in r.json()["results"]]
