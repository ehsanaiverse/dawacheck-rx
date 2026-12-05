"""extract_prescription() with a mocked Gemini answer: what the reading keeps, what it drops, and the prompt rules."""
import pytest

from app import config
from app.schemas import RxLine, RxScan
from app.services import compare as cmp
from app.services import extract
from app.services.gemini_client import GeminiResult

JPG = b"\xff\xd8\xff" + b"R" * 64  # not decodable: shrink_image passes it through unchanged


@pytest.fixture
def gemini(tmp_path, monkeypatch):
    """Replace Gemini with a fixed answer; returns the list of prompts it was sent."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(extract.get_settings(), "DEMO_CACHE", False)
    sent, answer = [], {}

    def fake(parts, prompt, schema, check=None, system=None, **kw):
        sent.append(prompt)
        assert system and "only read and extract" in system  # the system prompt goes with every reading
        return GeminiResult(answer["scan"], "mock-model", 5)

    monkeypatch.setattr(extract, "generate_json", fake)
    return lambda scan: answer.update(scan=scan) or sent


def rx(line_no, drug_text, legibility="clear", **kw):
    return RxLine(line_no=line_no, drug_text=drug_text, legibility=legibility, confidence=kw.pop("confidence", 0.9), **kw)


def test_prefixed_and_unprefixed_lines_are_both_kept(gemini):
    gemini(RxScan(lines=[
        rx(1, "Tab Augmentin", strength="625mg", dosage_form="Tab", frequency_raw="1+0+1", duration_raw="5 days"),
        rx(2, "Risek", strength="40mg", frequency_raw="OD"),  # no form word written
    ], image_issue="none"))
    lines = extract.extract_prescription(JPG, "image/jpeg").scan.lines
    assert [(ln.line_no, ln.drug_text, ln.dosage_form) for ln in lines] == [(1, "Tab Augmentin", "Tab"), (2, "Risek", None)]


def test_vital_signs_are_dropped_and_lines_renumbered(gemini):
    gemini(RxScan(lines=[
        rx(1, "BP 110/70 mmHg"),
        rx(2, "Calpol", strength="120mg/5ml", frequency_raw="TDS"),
        rx(3, "110/70"),
        rx(4, "Pulse 80/min"),
        rx(5, "Temp 99 °F"),
        rx(6, "Brufen", strength="400mg", frequency_raw="SOS"),
    ], image_issue="none"))
    lines = extract.extract_prescription(JPG, "image/jpeg").scan.lines
    assert [(ln.line_no, ln.drug_text) for ln in lines] == [(1, "Calpol"), (2, "Brufen")]


@pytest.mark.parametrize("text, strength", [
    ("Calpol", "120mg/5ml"), ("Tempra", None), ("Augmentin 1g", None), ("Brufen", None), ("Arinac", "200/30mg"),
])
def test_medicine_lines_are_never_taken_for_vitals(text, strength):
    assert not extract.is_vitals_line(text, strength)


def test_unreadable_line_stays_empty_and_is_never_compared(gemini):
    gemini(RxScan(lines=[rx(1, "", legibility="unreadable", confidence=0.1, frequency_raw="1+0+1")], image_issue="none"))
    [ln] = extract.extract_prescription(JPG, "image/jpeg").scan.lines
    assert ln.drug_text == "" and ln.legibility == "unreadable" and ln.strength is None and ln.dosage_form is None
    r = cmp.compare([cmp.LineIn(1, 1, ln.drug_text, ln.strength, ln.legibility, False)],
                    [cmp.PackIn(1, 0, "Augmentin", "amoxicillin", "625mg", "NO_ALERT_FOUND", "OK")])
    assert r.results[0].status == "CHECK_WITH_PHARMACIST" and r.results[0].pack_id is None


def test_prompt_states_the_reading_rules(gemini):
    sent = gemini(RxScan(lines=[], image_issue="none"))
    extract.extract_prescription(JPG, "image/jpeg")
    [prompt] = sent
    p = prompt.lower()
    assert "no form word" in p and "dosage_form null" in p and "never infer the form" in p
    assert "110/70 mmhg" in p and "diagnosis" in p and "header" in p
    assert "never write the patient's name" in p
    assert "partial" in p and "unreadable" in p and "drug_text to an empty string" in p
    assert "1+0+1" in p and "bd" in p and "duration" in p


# ---------- better reading: brand hint list, thinking level, image size ----------

def _capture(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(extract.get_settings(), "DEMO_CACHE", False)
    seen = {}

    def fake(parts, prompt, schema, check=None, system=None, **kw):
        seen.update(prompt=prompt, kw=kw, parts=parts)
        return GeminiResult(RxScan(lines=[rx(1, "Zantak", confidence=0.4, legibility="partial")], image_issue="none"),
                            "mock-model", 5)

    monkeypatch.setattr(extract, "generate_json", fake)
    return seen


def test_brand_names_are_in_the_prompt_as_a_hint_only(monkeypatch, tmp_path):
    seen = _capture(monkeypatch, tmp_path)
    extract.extract_prescription(JPG, "image/jpeg")
    p = seen["prompt"]
    assert "Calpol" in p and "Augmentin" in p            # brand names are listed
    assert "amoxicillin + clavulanic acid" not in p      # generic names are not
    low = p.lower()
    assert "only to help you read" in low and "clearly matches" in low
    assert "copy exactly what you see" in low and "do not guess" in low
    assert "do not pick a name from the list" in low and "do not replace" in low


def test_python_never_changes_the_name_gemini_read(monkeypatch, tmp_path):
    seen = _capture(monkeypatch, tmp_path)
    [ln] = extract.extract_prescription(JPG, "image/jpeg").scan.lines
    assert seen and ln.drug_text == "Zantak" and ln.legibility == "partial" and ln.confidence == 0.4


def test_only_the_prescription_asks_for_medium_thinking(monkeypatch, tmp_path):
    seen = _capture(monkeypatch, tmp_path)
    extract.extract_prescription(JPG, "image/jpeg")
    assert seen["kw"].get("thinking_level") == "medium"


def test_prescription_keeps_more_pixels_than_a_pack():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), "white").save(buf, "JPEG")
    rx_img = Image.open(io.BytesIO(extract.shrink_image(buf.getvalue(), "image/jpeg", extract.RX_MAX_SIDE_PX)[0]))
    pack_img = Image.open(io.BytesIO(extract.shrink_image(buf.getvalue(), "image/jpeg")[0]))
    assert max(rx_img.size) == 2400 and max(pack_img.size) == 1600
