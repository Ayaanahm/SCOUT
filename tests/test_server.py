from fastapi.testclient import TestClient

from scout.live import Live
from scout.server import create_app


def test_api(supply):
    with TestClient(create_app(live=Live(supply, go_live=120))) as c:
        assert c.get("/api/health").json()["ok"] is True
        s = c.post("/api/clock", json={"action": "step", "days": 10}).json()
        assert s["day"] == 130 and s["playing"] is False
        assert c.get("/api/skus/SKU1").status_code == 200
        assert c.get("/api/skus/NOPE").status_code == 404
        assert c.post("/api/clock", json={"action": "seek"}).status_code == 422
        assert c.post("/api/clock", json={"action": "fly"}).status_code == 422
        assert c.get("/").status_code == 200
