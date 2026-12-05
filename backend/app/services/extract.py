"""extract_packs() (P2) and extract_prescription() (P4). Gemini reads; nothing here decides."""
import io
import json
import logging
import re
from dataclasses import dataclass

from google.genai import types
from PIL import Image, ImageOps
from pydantic import ValidationError

from app.config import PROMPTS_DIR, get_settings
from app.schemas import PackScan, RxScan
from app.services import brand_generic, demo_cache
from app.services.gemini_client import GeminiError, generate_json


@dataclass
class PackExtraction:
    scan: PackScan
    cached: bool
    model_id: str | None
    latency_ms: int | None


log = logging.getLogger("dawacheck.extract")
MAX_SIDE_PX = 1600      # medicine packs
RX_MAX_SIDE_PX = 2400   # handwritten prescriptions: thin pen strokes need more pixels
JPEG_QUALITY = 90


def shrink_image(data: bytes, mime: str, max_side: int = MAX_SIDE_PX) -> tuple[bytes, str]:
    """Resize to at most max_side (default MAX_SIDE_PX) on the long side and re-encode as JPEG (smaller upload, faster Gemini).
    Falls back to the original bytes if Pillow can't read the image."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if (max(im.size) <= max_side and mime == "image/jpeg"
                    and im.getexif().get(0x0112, 1) == 1):  # already small and upright: re-encoding only adds bytes
                return data, mime
            im = ImageOps.exif_transpose(im)  # keep phone photos upright
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            if im.mode != "RGB":
                im = im.convert("RGB")
            out = io.BytesIO()
            im.save(out, "JPEG", quality=JPEG_QUALITY, optimize=True)
            return out.getvalue(), "image/jpeg"
    except (OSError, ValueError, Image.DecompressionBombError):
        return data, mime


@dataclass
class RxExtraction:
    scan: RxScan
    cached: bool
    model_id: str | None
    latency_ms: int | None


def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")  # read every call: editing needs no code change


def _cached_packs(images: list[tuple[bytes, str]]) -> PackExtraction | None:
    """Saved answer for these images: the whole upload's key first, else one saved answer per image
    (image_index renumbered to the upload order). None if any image has no valid saved answer."""
    hit = demo_cache.read(demo_cache.cache_key("packs", [b for b, _ in images]))
    try:
        if hit:
            return PackExtraction(PackScan.model_validate(hit["data"]), True, hit.get("model"), None)
    except (ValidationError, KeyError):
        pass  # broken cache file: try per image
    if len(images) < 2:
        return None
    items, issue, advice, models = [], "none", None, []
    for i, (b, _) in enumerate(images):
        one = demo_cache.read(demo_cache.cache_key("packs", [b]))
        try:
            scan = PackScan.model_validate(one["data"]) if one else None
        except (ValidationError, KeyError):
            scan = None
        if scan is None:
            return None
        items += [it.model_copy(update={"image_index": i}) for it in scan.items]
        if issue == "none" and scan.image_issue != "none":
            issue, advice = scan.image_issue, scan.retake_advice
        models.append(one.get("model"))
    model = models[0] if len(set(models)) == 1 else None
    return PackExtraction(PackScan(items=items, image_issue=issue, retake_advice=advice), True, model, None)


def extract_packs(images: list[tuple[bytes, str]], budget=None) -> PackExtraction:
    """images: (bytes, mime) in upload order. Raises GeminiError on failure.
    DEMO_CACHE=1: a saved answer is used before calling Gemini. Either way, if Gemini fails (quota, busy,
    timeout, no internet) and a saved answer exists, it is returned with cached=True instead of the error."""
    if get_settings().DEMO_CACHE and (hit := _cached_packs(images)):
        return hit

    n = len(images)

    def check(scan: PackScan) -> None:
        for item in scan.items:
            if not 0 <= item.image_index < n:
                raise ValueError(f"image_index {item.image_index} is out of range 0..{n - 1}")

    parts = [types.Part.from_bytes(data=d, mime_type=m) for d, m in (shrink_image(b, mime) for b, mime in images)]
    try:
        shared = {"budget": budget} if budget is not None else {}  # the chat shares one request budget
        result = generate_json(parts, _read_prompt("packs.txt"), PackScan, check, system=_read_prompt("system.txt"),
                               **shared)
    except GeminiError as e:
        if hit := _cached_packs(images):
            log.warning("gemini failed (%s); serving saved demo answer", e.code)
            return hit
        raise
    key = demo_cache.cache_key("packs", [b for b, _ in images])  # original bytes, so cache hits stay stable
    demo_cache.write(key, "packs", result.model_id, result.data.model_dump())
    if n > 1 and result.data.image_issue == "none":  # also save per image, so other combinations replay too
        for i, (b, _) in enumerate(images):
            mine = [it.model_copy(update={"image_index": 0}) for it in result.data.items if it.image_index == i]
            if mine:
                demo_cache.write(demo_cache.cache_key("packs", [b]), "packs", result.model_id,
                                 PackScan(items=mine, image_issue="none").model_dump())
    return PackExtraction(result.data, False, result.model_id, result.latency_ms)


# A vital sign the model returned as if it were a medicine line ("BP 110/70 mmHg", "Pulse 80/min", "Temp 99 F").
_VITALS = re.compile(r"\b(?:mm\s*hg|bp|b\.p\.?|blood\s+pressure|pulse|bpm|spo2|sp\s*o2|temp|temperature|"
                     r"resp(?:iratory)?\s+rate|rr|weight|wt|height|ht|bmi)\b|°\s*[cf]\b", re.IGNORECASE)
_BARE_READING = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")  # "110/70" with nothing else
_DRUG_UNIT = re.compile(r"\d\s*(?:mg|mcg|ml|g|iu)\b", re.IGNORECASE)


def is_vitals_line(drug_text: str | None, strength: str | None) -> bool:
    """True only for an obvious vital-sign reading with no medicine strength (a safety net behind the prompt)."""
    text = (drug_text or "").strip()
    if not text or _DRUG_UNIT.search(f"{text} {strength or ''}"):
        return False
    return bool(_VITALS.search(text) or _BARE_READING.fullmatch(text))


def drop_vitals(scan: RxScan) -> RxScan:
    lines = [ln for ln in scan.lines if not is_vitals_line(ln.drug_text, ln.strength)]
    if len(lines) == len(scan.lines):
        return scan
    log.info("dropped %d vital-sign line(s) from the prescription reading", len(scan.lines) - len(lines))
    return scan.model_copy(update={"lines": [ln.model_copy(update={"line_no": i}) for i, ln in enumerate(lines, 1)]})


def _brand_names() -> list[str]:
    """Brand names only (never generics) from the seed list, in file order, without repeats."""
    try:
        entries = json.loads(brand_generic.SEED_PATH.read_text(encoding="utf-8"))["entries"]
    except (OSError, ValueError, KeyError):
        return []
    return list(dict.fromkeys(str(e["brand"]).strip() for e in entries if str(e.get("brand", "")).strip()))


def rx_prompt() -> str:
    """prescription.txt plus a hint list of common Pakistani brand names. It only helps reading: nothing in Python
    ever swaps or corrects what Gemini returns, and the user confirms every line."""
    names = _brand_names()
    base = _read_prompt("prescription.txt")
    if not names:
        return base
    return (f"{base}\n\nCommon Pakistani brand names (a hint for reading only): {', '.join(names)}.\n"
            "Use this list only to help you read. Write a name from it only when the handwriting clearly matches "
            "that name. Otherwise copy exactly what you see, letter by letter. Do not guess. Do not pick a name "
            "from the list because it looks close, and do not replace what is written with a name from the list.")


def _cached_rx(image: bytes) -> RxExtraction | None:
    hit = demo_cache.read(demo_cache.cache_key("prescription", [image]))
    try:
        return RxExtraction(drop_vitals(RxScan.model_validate(hit["data"])), True, hit.get("model"), None) if hit else None
    except (ValidationError, KeyError):
        return None  # broken cache file


def extract_prescription(image: bytes, mime: str) -> RxExtraction:
    """One prescription photo. Same cache rules as extract_packs (SPEC 7.5). Raises GeminiError on failure."""
    if get_settings().DEMO_CACHE and (hit := _cached_rx(image)):
        return hit
    data, sent_mime = shrink_image(image, mime, RX_MAX_SIDE_PX)
    try:
        result = generate_json([types.Part.from_bytes(data=data, mime_type=sent_mime)],
                               rx_prompt(), RxScan, system=_read_prompt("system.txt"),
                               thinking_level="medium")
    except GeminiError as e:
        if hit := _cached_rx(image):
            log.warning("gemini failed (%s); serving saved demo answer", e.code)
            return hit
        raise
    demo_cache.write(demo_cache.cache_key("prescription", [image]), "prescription", result.model_id,
                     result.data.model_dump())
    return RxExtraction(drop_vitals(result.data), False, result.model_id, result.latency_ms)
