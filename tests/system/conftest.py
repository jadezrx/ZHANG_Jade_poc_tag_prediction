# Black box : outils des tests system. Rien du projet n'est importé : on ne connaît l'API que par HTTP.
"""Adresse de l'API testée, et attente de son réveil (cold start de Render : jusqu'à une minute ou plus)."""
import os
import time

import pytest
import requests

WAKE_TIMEOUT = 120      # secondes d'attente maximale de /health
TIMEOUT = 30            # secondes par requête


class Api:
    """Petit client HTTP vers l'API testée : get/post sur un chemin relatif."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def get(self, path: str, **kwargs) -> requests.Response:
        return requests.get(self.base_url + path, timeout=TIMEOUT, **kwargs)

    def post(self, path: str, **kwargs) -> requests.Response:
        return requests.post(self.base_url + path, timeout=TIMEOUT, **kwargs)


def wait_for_health(api: Api, timeout: float = WAKE_TIMEOUT) -> None:
    """Interroge /health jusqu'à une réponse 200 ; échoue après `timeout` secondes."""
    deadline = time.monotonic() + timeout
    last = "aucune réponse"
    while time.monotonic() < deadline:
        try:
            response = api.get("/health")
            if response.status_code == 200:
                return
            last = f"HTTP {response.status_code}"
        except requests.RequestException as error:
            last = type(error).__name__
        time.sleep(3)
    pytest.fail(f"l'API {api.base_url} ne répond pas sur /health après {timeout} s ({last})")


@pytest.fixture(scope="session")
def api(request) -> Api:
    base_url = (request.config.getoption("--base-url") or os.environ.get("API_BASE_URL")
                or "http://localhost:8000")
    client = Api(base_url)
    wait_for_health(client)
    return client


@pytest.fixture(scope="session")
def models(api) -> list[dict]:
    """Le détail (GET /models/{name}) de chaque modèle servi."""
    names = [m["name"] for m in api.get("/models").json()]
    return [api.get(f"/models/{name}").json() for name in names]
