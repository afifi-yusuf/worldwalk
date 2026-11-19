import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(synthetic_store):
    from worldwalk.server import app

    return TestClient(app)


def test_status_and_catalogue(client):
    s = client.get("/api/status").json()
    assert s["panos"] >= 20 and "tiny" in s["graphs"]
    panos = client.get("/api/panos", params={"in_graph": "tiny"}).json()
    assert len(panos) >= 20
    pid = panos[0]["id"]
    assert client.get(f"/api/panos/{pid}/image").status_code == 200
    assert client.get(f"/api/panos/{pid}/thumb").status_code == 200
    r = client.get(f"/api/panos/{pid}/view", params={"yaw": 45, "w": 64, "h": 48})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_journey_roundtrip(client):
    panos = client.get("/api/panos", params={"in_graph": "tiny"}).json()
    body = {"model": "tiny", "start": panos[0]["id"], "end": panos[-1]["id"], "degrees": 720}
    j = client.post("/api/journey", json=body).json()
    assert j["segments"][0]["pano"] == panos[0]["id"]
    assert j["segments"][-1]["pano"] == panos[-1]["id"]
    again = client.get(f"/api/journey/{j['id']}").json()
    assert again["id"] == j["id"]
    nb = client.get(f"/api/neighbors/{panos[0]['id']}", params={"model": "tiny"}).json()
    assert nb["neighbors"]
    rr = client.get(f"/api/retrieve/{panos[0]['id']}", params={"models": "tiny,gist", "k": 3}).json()
    assert set(rr["results"]) == {"tiny", "gist"}


def test_prompt_needs_text_model(client):
    r = client.get("/api/search", params={"q": "desert"})
    assert r.status_code == 400


def test_ratings_and_study(client):
    assert client.post("/api/ratings", json={"rating": 4, "method": "cosine", "align": "none", "color": True}).json()["ok"]
    assert client.post("/api/ratings", json={"rating": 9}).status_code == 400
    t = client.get("/api/study/next", params={"model": "tiny"}).json()
    assert t["left"] != t["right"]
    ok = client.post("/api/study", json={"choice": "left", "left": t["left"], "right": t["right"]}).json()
    assert ok["ok"]
    stats = client.get("/api/study/stats").json()
    assert stats["n_judgements"] >= 1
