import json
import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
import api

client = TestClient(api.app)
actor = {"actor": "test"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB", str(tmp_path / "test.sqlite"))
    for key in ("URL", "KEY", "MODEL"):
        monkeypatch.delenv("GPTASTRA_" + key, raising=False)
    with api.database() as db:
        with api.sqlite3.connect(original) as source:
            db.executescript("\n".join(row[0] + ";" for row in source.execute(
                "SELECT sql FROM sqlite_master WHERE type='table'")))


original = api.DB


def test_review():
    assert client.post("/incidents/predict", json=dict(actor=" ", report="invalid")).status_code == 422
    item = client.post("/incidents/predict", json=dict(actor="test", report="Collision near Main Street")).json()
    assert item["prediction"]["flags"]
    path = f"/incidents/{item['id']}/checklist"
    first = client.post(path, json=actor).json()["draft"]
    data = dict(actor="op", incident_id=item["id"], category="Road hazard", severity="Low",
                location="Main", decision="Rejected", steps=[], draft_token=first["created_token"])
    latest = client.post(path, json=actor, params={"category":"Road hazard"}).json()["draft"]
    assert client.post("/incidents", json=data).status_code == 409
    data["draft_token"] = latest["created_token"]
    assert client.post("/incidents", json=data).json()["status"] == "Rejected"
    assert client.post("/incidents", json=data).status_code == 409
    assert len(client.get("/incidents?q=main&status=Rejected").json()) == 1


def test_provider(monkeypatch):
    for key in ("URL", "KEY", "MODEL"):
        monkeypatch.setenv("GPTASTRA_" + key, "https://example.invalid")
    selection = dict(evidence=["collision"], optional_indices=[1])
    def fake(*args, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", args[0]),
            json={"choices":[{"message":{"content":json.dumps(selection)}}]})
    monkeypatch.setattr(httpx, "post", fake)
    args = ("collision", {"facts":{}}, "Collision")
    result = api.draft(*args)
    assert result["steps"] == api.BOOK["required"] + [api.BOOK["topics"]["Collision"], api.BOOK["optional"][1]]
    selection["evidence"] = ["invented"]
    assert api.draft(*args)["source"] == "Local fallback"


def test_ui(monkeypatch):
    monkeypatch.setattr(httpx, "request", lambda method, url, **kw:
        client.request(method, httpx.URL(url).path, params=kw["params"], json=kw["json"]))
    ui = AppTest.from_file("app.py", default_timeout=20).run()
    def click(label):
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.exception
    ui.sidebar.text_input[0].set_value("reviewer").run()
    click("Use sample report")
    click("Analyze report")
    assert ui.metric[0].value == "Collision"
    assert next(b for b in ui.button if b.label == "Approve review").disabled
    ui.selectbox[0].select("Road hazard").run()
    click("Draft checklist for selected category")
    ui.text_area[0].set_value("Edited step").run()
    ui.checkbox[0].check().run()
    click("Approve review")
    click("Incident history")
    click("Open")
    item = api.detail(1)
    assert item["review"]["steps"] == ["Edited step"]
    assert item["category"] == "Road hazard"
    assert len(item["events"]) == 4
