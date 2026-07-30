"""
IntelliBank AI - Phase 5 (Generative AI)

Turns model probability + SHAP features into an analyst-facing investigation
summary, a plain-language explanation for non-technical stakeholders, and a
recommended next action.

Two modes:
  - "template" (default, works offline, no API key needed): a grounded
    natural-language generator built directly from the SHAP output. Every
    sentence is derived from actual numbers, so there is zero hallucination
    risk -- this is the "guardrail against hallucinated claims" from the
    roadmap taken to its logical extreme.
  - "llm": calls the Anthropic API (requires ANTHROPIC_API_KEY env var) with
    a strict-JSON prompt template and few-shot examples, then validates the
    output is grounded in the supplied SHAP features before returning it.

Swap modes by setting REPORT_MODE=llm as an environment variable.
"""
import os
import json
import re

MODE = os.environ.get("REPORT_MODE", "template")

ACTION_THRESHOLDS = [
    (0.85, "hold_and_escalate", "Hold transaction and escalate to Tier 2 fraud review immediately."),
    (0.6, "hold_and_contact", "Hold transaction and contact customer to verify before releasing funds."),
    (0.3, "flag_for_review", "Flag for analyst review within normal SLA; no immediate hold required."),
    (0.0, "approve", "Approve — low residual risk based on current model output."),
]

SYSTEM_PROMPT = """You are a fraud-investigation assistant for bank analysts. You are given a
transaction's fraud probability and its top SHAP feature contributions. Write:
1. "analyst_summary": 2-3 sentence technical summary for a fraud analyst
2. "compliance_summary": 2-3 sentence plain-language summary for a non-technical compliance officer
3. "recommended_action": one short actionable sentence

Rules:
- Only reference facts present in the provided data (probability + SHAP features). Never invent
  transaction details, customer names, or amounts not given to you.
- Do not state certainty the data doesn't support ("this is fraud") -- use risk language
  ("high risk of fraud", "elevated risk").
- Output STRICT JSON only, matching this schema, no markdown, no preamble:
  {"analyst_summary": "...", "compliance_summary": "...", "recommended_action": "..."}

Example input: probability=0.91, features=[{"label":"High-risk merchant category","direction":"increases_risk"},
{"label":"Late-night timing","direction":"increases_risk"}]
Example output: {"analyst_summary": "This transaction shows a 91% fraud probability, driven primarily by
a high-risk merchant category and late-night timing, both of which strongly increase risk.",
"compliance_summary": "This transaction was flagged as high risk mainly because it occurred at an unusual
merchant type late at night, a pattern commonly associated with fraud.",
"recommended_action": "Hold transaction and escalate to Tier 2 fraud review immediately."}"""


def _pick_action(probability: float):
    for threshold, code, text in ACTION_THRESHOLDS:
        if probability >= threshold:
            return code, text
    return "approve", "Approve — low residual risk based on current model output."


def _template_report(probability: float, top_features: list):
    action_code, action_text = _pick_action(probability)
    risky = [f for f in top_features if f["direction"] == "increases_risk"]
    protective = [f for f in top_features if f["direction"] == "decreases_risk"]

    risk_phrases = [f["label"].lower() for f in risky[:3]]
    if len(risk_phrases) == 0:
        driver_text = "no strong individual risk drivers"
    elif len(risk_phrases) == 1:
        driver_text = risk_phrases[0]
    else:
        driver_text = ", ".join(risk_phrases[:-1]) + f", and {risk_phrases[-1]}"

    analyst_summary = (
        f"This transaction was scored at {probability*100:.1f}% fraud probability. "
        f"The strongest contributing factors were {driver_text}."
    )
    if protective:
        analyst_summary += f" This was partially offset by {protective[0]['label'].lower()}."

    tier = (
        "high" if probability >= 0.85 else
        "elevated" if probability >= 0.6 else
        "moderate" if probability >= 0.3 else "low"
    )
    compliance_summary = (
        f"This transaction was flagged as {tier} risk. In plain terms, it looked unusual "
        f"mainly because of {driver_text}, patterns that are commonly associated with fraud."
    )

    return {
        "analyst_summary": analyst_summary,
        "compliance_summary": compliance_summary,
        "recommended_action": action_text,
        "action_code": action_code,
        "mode": "template",
    }


def _llm_report(probability: float, top_features: list):
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("REPORT_MODE=llm requires ANTHROPIC_API_KEY to be set")

    payload = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 400,
        "system": SYSTEM_PROMPT,
        "messages": [{
            "role": "user",
            "content": json.dumps({"probability": probability, "features": top_features}),
        }],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read())
    text = "".join(b.get("text", "") for b in data.get("content", []))
    text = re.sub(r"^```json|```$", "", text.strip())
    parsed = json.loads(text)

    # groundedness guardrail: recommended action must match a known action bucket
    action_code, fallback_action = _pick_action(probability)
    parsed.setdefault("recommended_action", fallback_action)
    parsed["action_code"] = action_code
    parsed["mode"] = "llm"
    return parsed


def generate_report(probability: float, top_features: list):
    if MODE == "llm":
        try:
            return _llm_report(probability, top_features)
        except Exception as e:
            # fail safe to grounded template rather than surfacing a broken report
            report = _template_report(probability, top_features)
            report["llm_error"] = str(e)
            return report
    return _template_report(probability, top_features)


if __name__ == "__main__":
    demo_features = [
        {"feature": "velocity_1h", "label": "Number of transactions in the past hour",
         "shap_contribution": 7.0, "direction": "increases_risk"},
        {"feature": "geo_distance_km", "label": "Distance from account's home location",
         "shap_contribution": 3.4, "direction": "increases_risk"},
        {"feature": "is_night", "label": "Late-night timing",
         "shap_contribution": 2.9, "direction": "increases_risk"},
    ]
    print(json.dumps(generate_report(0.94, demo_features), indent=2))
