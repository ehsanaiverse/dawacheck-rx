"""Pack reading with mocked Gemini answers: the backend keeps exactly what was read and never fills a gap."""
import pytest
from fastapi.testclient import TestClient

from app import config
from app import db as dbmod
from app.main import app
from app.routers import checks as checks_router
from app.schemas import PackItem, PackScan
from app.services import extract
from app.services.extract import PackExtraction
from app.services.gemini_client import GeminiResult

JPG = b"\xff\xd8\xff" + b"P" * 64  # not decodable: shrink_image passes it through unchanged
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def item(**kw):
    base = dict(brand_name=None, generic_name=None, strength=None, batch_no=None, exp_raw=None,
                has_2d_barcode=False, legibility="clear", confidence=0.9, image_index=0)
    return PackItem(**{**base, **kw})


@pytest.fixture
def gemini(tmp_path, monkeypatch):
    """extract_packs with Gemini replaced by a fixed answer; returns what Gemini was sent."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(extract.get_settings(), "DEMO_CACHE", False)
    sent, answer = {}, {}

    def fake(parts, prompt, schema, check=None, system=None, **kw):
        sent.update(prompt=prompt, system=system)
        if check:
            check(answer["scan"])
        return GeminiResult(answer["scan"], "mock-model", 5)

    monkeypatch.setattr(extract, "generate_json", fake)
    return lambda scan: answer.update(scan=scan) or sent


def upload(client, monkeypatch, scan):
    monkeypatch.setattr(checks_router, "extract_packs", lambda images: PackExtraction(scan, False, "mock", 5))
    check_id = client.post("/api/checks").json()["check_id"]
    r = client.post(f"/api/checks/{check_id}/packs", files=[("images", ("a.png", PNG, "image/png"))])
    assert r.status_code == 200
    return r.json()["packs"]


@pytest.fixture
def client(tmp_path):
    """The app on a temporary database (as in test_api)."""
    dbmod.init_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with TestClient(app) as c:
        yield c
    dbmod.engine.dispose()


def test_sideways_urdu_only_pack_keeps_its_urdu_name(gemini):
    gemini(PackScan(items=[item(brand_name="اومیگا", strength="20 mg", batch_no="250972", exp_raw="06/27")],
                    image_issue="none"))
    [p] = extract.extract_packs([(JPG, "image/jpeg")]).scan.items
    assert p.brand_name == "اومیگا" and p.generic_name is None  # not translated, not filled in


def test_urdu_only_pack_through_the_api(client, monkeypatch):
    [p] = upload(client, monkeypatch, PackScan(items=[item(brand_name="اومیگا", batch_no="250972", exp_raw="06/27")],
                                              image_issue="none"))
    assert p["brand_name"] == "اومیگا" and p["generic_name"] is None
    assert p["exp_date"] == "2027-06-30" and p["expiry_status"] in ("OK", "EXPIRES_SOON", "EXPIRED")


def test_blurry_batch_stays_empty_and_is_never_cleared(client, monkeypatch):
    [p] = upload(client, monkeypatch, PackScan(items=[
        item(brand_name="Panadol", batch_no=None, exp_raw=None, legibility="partial", confidence=0.3)], image_issue="none"))
    assert p["batch_no"] is None and p["exp_raw"] is None
    assert p["alert_status"] == "UNREADABLE"   # never "no alert found" for a batch nobody could read
    assert p["expiry_status"] == "UNKNOWN"     # amber, never a guessed date


def test_brand_only_pack_has_no_generic(client, monkeypatch):
    [p] = upload(client, monkeypatch, PackScan(items=[item(brand_name="Risek", strength="40mg", batch_no="A1")],
                                              image_issue="none"))
    assert p["brand_name"] == "Risek" and p["generic_name"] is None


def test_packs_prompt_and_system_prompt_are_sent(gemini):
    sent = gemini(PackScan(items=[], image_issue="none"))
    extract.extract_packs([(JPG, "image/jpeg")])
    p, s = sent["prompt"].lower(), sent["system"].lower()
    for rule in ("sideways", "urdu script", "do not translate", "never fill it in from memory",
                 "never add or change a unit", "never reformat", "labelled exp", "use before",
                 "0 and o", "1 and i and l", "copy the shape you actually see", "never invent a batch"):
        assert rule in p, rule
    for rule in ("only read and extract", "never say or imply that a medicine is safe", "never judge a dose",
                 "never give medical advice", "never output a patient's name", "empty field is always better",
                 "output only the requested json"):
        assert rule in s, rule


def test_system_prompt_reaches_the_gemini_config(monkeypatch):
    from app.services import gemini_client
    seen = {}

    class Models:
        def generate_content(self, model, contents, config):
            seen["system"] = config.system_instruction
            return type("R", (), {"text": PackScan(items=[], image_issue="none").model_dump_json()})()

    class Client:
        def __init__(self, api_key):
            self.models = Models()

    monkeypatch.setattr(gemini_client.genai, "Client", Client)
    monkeypatch.setattr(gemini_client.get_settings(), "GEMINI_API_KEY", "test-key")
    gemini_client.generate_json([], "read the pack", PackScan, system="only read and extract")
    assert seen["system"] == "only read and extract"


def test_packs_do_not_ask_for_more_thinking(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(extract.get_settings(), "DEMO_CACHE", False)
    seen = {}

    def fake(parts, prompt, schema, check=None, system=None, **kw):
        seen.update(kw=kw, prompt=prompt)
        return GeminiResult(PackScan(items=[], image_issue="none"), "mock-model", 5)

    monkeypatch.setattr(extract, "generate_json", fake)
    extract.extract_packs([(JPG, "image/jpeg")])
    assert "thinking_level" not in seen["kw"] and "Common Pakistani brand names" not in seen["prompt"]


def test_thinking_level_reaches_the_gemini_config(monkeypatch):
    from app.services import gemini_client
    levels = []

    class Models:
        def generate_content(self, model, contents, config):
            levels.append(config.thinking_config.thinking_level)
            return type("R", (), {"text": PackScan(items=[], image_issue="none").model_dump_json()})()

    class Client:
        def __init__(self, api_key):
            self.models = Models()

    monkeypatch.setattr(gemini_client.genai, "Client", Client)
    monkeypatch.setattr(gemini_client.get_settings(), "GEMINI_API_KEY", "test-key")
    gemini_client.generate_json([], "p", PackScan)
    gemini_client.generate_json([], "p", PackScan, thinking_level="medium")
    assert [str(x).lower().split(".")[-1] for x in levels] == ["low", "medium"]
