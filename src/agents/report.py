"""Report agent: a short structured note (finding, confidence, review recommendation).

Two engines:
* ``template`` (default, deterministic): always available, also the fallback;
* ``llm``: Anthropic API. Key from ANTHROPIC_API_KEY (or an `ant auth login` profile), model name from
  MEDSEG_LLM_MODEL (never hard-coded). The LLM only receives the measurements JSON, the critic risk and the status.

Every generated text goes through ``validate_report``: each number must exist in the measurements (or be the
risk), physical units and diagnostic vocabulary are forbidden, and the three sections must be present.
If validation fails, or the LLM is unavailable, the template is used instead (rule 7 of CLAUDE.md).
Research prototype, not a medical device: no diagnosis, no clinical claim.
"""
import json
import os
import re

SECTIONS = ("Finding:", "Confidence:", "Review recommendation:")
DISCLAIMER = "Research prototype, not a medical device. This note is not a diagnosis."
FORBIDDEN = re.compile(r"\b(mm|cm|millimet\w*|centimet\w*|malignan\w*|benign|cancer\w*|carcinoma\w*|adenoma\w*|"
                       r"hyperplastic|dysplas\w*|tumou?r\w*|diagnos\w*|biopsy|resect\w*)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")

STATUS_TEXT = {
    "accepted": "accepted automatically by the critic",
    "accepted_after_retry": "accepted by the critic after a re-segmentation",
    "needs_human": "escalated to human review by the critic",
}

SYSTEM_PROMPT = """You write a short note about an automatic polyp segmentation produced by a research prototype.
You receive only a JSON object with measurements computed by code, the critic risk (estimated probability that \
the mask is wrong) and the decision status.
Write exactly three short paragraphs, each starting with its label on the same line:
Finding: where the segmented region is and how large it is, using only the given measurements.
Confidence: what the critic risk and the uncertainty values say about the reliability of the mask.
Review recommendation: whether a human should check the mask, consistent with the status.
Strict rules:
- Every number you write must appear verbatim in the JSON. Do not compute, convert or round new numbers.
- Sizes are in pixels or % of the image only. Never use mm or cm.
- If n_tiny_fragments is above 0, describe the mask as n_regions main region(s) and n_tiny_fragments tiny \
fragments; all other measurements refer to the main region(s) only.
- No diagnosis, no histology, no clinical advice, no treatment suggestion. Do not name a disease.
- Plain text, no Markdown, under 120 words."""


# ------------------------------------------------------------------ numbers allowed in a report
def _flatten(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _flatten(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _flatten(v)
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, (int, float)):
        yield float(x)


def report_payload(measurements: dict, risk: float, status: str) -> dict:
    """The only information given to the report engines (risk rounded once, here)."""
    return {"status": status, "critic_risk": round(float(risk), 3), "measurements": measurements}


def allowed_numbers(payload: dict) -> set:
    return {round(v, 6) for v in _flatten(payload)}


def validate_report(text: str, payload: dict) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "empty text"
    missing = [s for s in SECTIONS if s not in text]
    if missing:
        return False, f"missing sections {missing}"
    m = FORBIDDEN.search(text)
    if m:
        return False, f"forbidden term '{m.group(0)}'"
    ok = allowed_numbers(payload)
    for tok in NUMBER.findall(text):
        if round(float(tok), 6) not in ok:
            return False, f"number '{tok}' not found in the measurements"
    return True, "ok"


# ------------------------------------------------------------------ engines
def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def regions_phrase(m: dict) -> str:
    """'one connected region', '3 separate regions', or '1 main region and 2 tiny fragments'."""
    n, k = m["n_regions"], m.get("n_tiny_fragments", 0)
    if k:
        return f"{_plural(n, 'main region')} and {_plural(k, 'tiny fragment')}"
    return "one connected region" if n == 1 else f"{n} separate regions"


def template_report(payload: dict) -> str:
    m, risk, status = payload["measurements"], payload["critic_risk"], payload["status"]
    if m.get("empty"):
        finding = "Finding: the model did not segment any region in this image."
    else:
        finding = (f"Finding: the model segmented {regions_phrase(m)} covering {m['area_pct']}% of the image "
                   f"({m['area_px']} pixels, equivalent diameter {m['equivalent_diameter_px']} pixels), "
                   f"centred in the {m['grid_region']} part of the image.")
        if m.get("n_tiny_fragments"):
            finding += " Tiny fragments are left out of these measurements."
    conf = f"Confidence: the critic estimates a failure risk of {risk}"
    if "contour_uncertainty_mean_std" in m:
        conf += f"; mean MC-Dropout standard deviation on the contour is {m['contour_uncertainty_mean_std']}"
    conf += "."
    if status == "needs_human":
        rec = "Review recommendation: the case was escalated; a human reviewer should check or correct the mask."
    else:
        rec = (f"Review recommendation: the mask was {STATUS_TEXT.get(status, status)}; "
               "routine spot-checking is still advised.")
    return "\n".join([finding, conf, rec])


class AnthropicLLM:
    """Minimal Anthropic Messages client. Needs `pip install anthropic`, credentials and MEDSEG_LLM_MODEL."""

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("MEDSEG_LLM_MODEL")
        if not self.model:
            raise RuntimeError("MEDSEG_LLM_MODEL is not set")
        import anthropic                      # lazy: tests and the template engine never need it
        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> str:
        r = self.client.messages.create(model=self.model, max_tokens=2048, system=system,
                                        messages=[{"role": "user", "content": user}])
        if r.stop_reason == "refusal":
            raise RuntimeError("model refused")
        return "".join(b.text for b in r.content if b.type == "text").strip()


def build_report(measurements: dict, risk: float, status: str, engine: str = "template", llm=None) -> dict:
    """Returns {text, engine_requested, engine_used, validated, reason, disclaimer}."""
    payload = report_payload(measurements, risk, status)
    out = {"engine_requested": engine, "disclaimer": DISCLAIMER}
    if engine == "llm":
        try:
            llm = llm or AnthropicLLM()
            text = llm.complete(SYSTEM_PROMPT, json.dumps(payload, indent=1))
            ok, reason = validate_report(text, payload)
            if ok:
                return {**out, "text": text, "engine_used": "llm", "validated": True, "reason": reason}
            out["reason"] = f"LLM text rejected by validator: {reason}"
        except Exception as e:  # missing key / package / network / refusal -> deterministic fallback
            out["reason"] = f"LLM unavailable: {type(e).__name__}: {e}"
    text = template_report(payload)
    ok, reason = validate_report(text, payload)
    if not ok:                                   # the template must always pass; fail loudly in tests
        raise AssertionError(f"template report failed validation: {reason}")
    return {**out, "text": text, "engine_used": "template", "validated": True,
            "reason": out.get("reason", "template engine requested")}
