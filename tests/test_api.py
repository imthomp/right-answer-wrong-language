from fastapi.testclient import TestClient

from app import create_app


class FakeService:
    def __init__(self, ready=True):
        self.ready = ready

    def generate(self, context, question):
        return f"{question}: {context[:5]}"


def test_health_reports_readiness():
    client = TestClient(create_app(FakeService(ready=True), load_on_startup=False))
    assert client.get("/health").json() == {"status": "ready"}


def test_generate_uses_injected_service():
    client = TestClient(create_app(FakeService(), load_on_startup=False))
    response = client.post("/generate", json={"context": "context", "question": "where"})
    assert response.status_code == 200
    assert response.json() == {"answer": "where: conte"}


def test_generate_returns_503_until_model_is_ready():
    client = TestClient(create_app(FakeService(ready=False), load_on_startup=False))
    response = client.post("/generate", json={"context": "context", "question": "where"})
    assert response.status_code == 503
