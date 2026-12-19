"""
scoring.py -- Hard-constraint eligibility funnel + LLM strategic scoring.

Two-stage evaluation:
  1. Deterministic hard-gate checks (turnover, experience, EMD, jurisdiction, certs)
     → returns ELIGIBLE / CONDITIONAL / DISQUALIFIED
  2. LLM-powered strategic match scoring (capped at 25 if DISQUALIFIED)
"""

import json
import logging
import math
from typing import Any, Dict, List

from tender_extraction.extraction import (
    _build_mistral_prompt,
    _call_llm,
    _repair_json,
    load_model,
)
from tender_extraction.schemas import ExtractionResult

logger = logging.getLogger(__name__)


def _nonnegative_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def evaluate_hard_gates(
    profile: Dict[str, Any],
    result: ExtractionResult | Dict[str, Any],
) -> Dict[str, Any]:
    """
    Deterministic eligibility evaluation against extracted tender requirements.

    Checks five hard gates:
      1. Turnover Gate (with MSE relaxation)
      2. Experience Gate (with MSE relaxation)
      3. EMD Capacity Gate (with MSE / Startup exemption)
      4. Jurisdiction / State Gate
      5. Certification & Exclusion Gate

    Returns:
        {
          "eligibility_status": "ELIGIBLE" | "CONDITIONAL" | "DISQUALIFIED",
          "gate_results": [ { "gate": str, "status": str, "reason": str } ],
          "hard_gates_passed": bool,
        }
    """
    if isinstance(result, ExtractionResult):
        result = result.model_dump()

    gates: List[Dict[str, str]] = []

    is_mse = bool(profile.get("is_mse_registered", False))
    is_startup = bool(profile.get("is_startup_registered", False))
    bidder_turnover = _nonnegative_number(profile.get("avg_annual_turnover_3yr"))
    bidder_experience = _nonnegative_number(profile.get("years_of_experience"))
    bidder_emd_cap = _nonnegative_number(profile.get("max_emd_capacity"))
    bidder_states = {s.strip().lower() for s in profile.get("operating_states", [])}
    bidder_certs = {c.strip().lower() for c in profile.get("certifications", [])}
    bidder_exclusions = {e.strip().lower() for e in profile.get("exclusions", [])}

    eligibility = result.get("eligibility_criteria") or {}
    emd_info = result.get("emd_and_exemptions") or {}
    delivery_locs = result.get("delivery_locations") or []
    boq_items = result.get("boq_items") or []

    min_turnover = _nonnegative_number(eligibility.get("min_avg_annual_turnover"))
    mse_turnover_relaxation = eligibility.get("mse_turnover_relaxation", False)

    if min_turnover is None or (min_turnover > 0 and bidder_turnover is None):
        gates.append({
            "gate": "Turnover", "status": "CONDITIONAL",
            "reason": "Check the tender's turnover threshold." if min_turnover is None
            else "Enter the bidder's turnover to compare with the tender threshold.",
        })
    elif min_turnover > 0:
        if is_mse and mse_turnover_relaxation:
            relaxed_turnover = min_turnover * 0.5
            if bidder_turnover >= relaxed_turnover:
                gates.append({
                    "gate": "Turnover",
                    "status": "PASS",
                    "reason": (
                        f"Bidder turnover {bidder_turnover:,.0f} >= relaxed MSE "
                        f"threshold {relaxed_turnover:,.0f} (50% of {min_turnover:,.0f}); "
                        "MSE turnover relaxation applied."
                    ),
                })
            else:
                gates.append({
                    "gate": "Turnover",
                    "status": "FAIL",
                    "reason": (
                        f"Bidder turnover {bidder_turnover:,.0f} < relaxed MSE "
                        f"threshold {relaxed_turnover:,.0f} (50% of {min_turnover:,.0f}); "
                        "MSE turnover relaxation does not meet the minimum."
                    ),
                })
        elif bidder_turnover >= min_turnover:
            gates.append({
                "gate": "Turnover",
                "status": "PASS",
                "reason": f"Bidder turnover {bidder_turnover:,.0f} >= required {min_turnover:,.0f}.",
            })
        else:
            gates.append({
                "gate": "Turnover",
                "status": "FAIL",
                "reason": (
                    f"Bidder turnover {bidder_turnover:,.0f} < required {min_turnover:,.0f}. "
                    f"MSE relaxation: {'not applicable' if not is_mse else 'not offered by tender'}."
                ),
            })
    else:
        gates.append({
            "gate": "Turnover",
            "status": "PASS",
            "reason": "No minimum turnover specified in tender.",
        })

    min_exp = _nonnegative_number(eligibility.get("min_experience_years"))
    mse_exp_relaxation = eligibility.get("mse_experience_relaxation", False)

    if min_exp is None or (min_exp > 0 and bidder_experience is None):
        gates.append({
            "gate": "Experience", "status": "CONDITIONAL",
            "reason": "Check the tender's minimum experience requirement." if min_exp is None
            else "Enter the bidder's years of experience to compare with the tender requirement.",
        })
    elif min_exp > 0:
        if is_mse and mse_exp_relaxation:
            gates.append({
                "gate": "Experience",
                "status": "PASS",
                "reason": (
                    f"Bidder experience {bidder_experience} yrs vs required {min_exp} yrs. "
                    f"MSE experience relaxation applied."
                ),
            })
        elif bidder_experience >= min_exp:
            gates.append({
                "gate": "Experience",
                "status": "PASS",
                "reason": f"Bidder experience {bidder_experience} yrs >= required {min_exp} yrs.",
            })
        else:
            gates.append({
                "gate": "Experience",
                "status": "FAIL",
                "reason": (
                    f"Bidder experience {bidder_experience} yrs < required {min_exp} yrs. "
                    f"MSE relaxation: {'not applicable' if not is_mse else 'not offered by tender'}."
                ),
            })
    else:
        gates.append({
            "gate": "Experience",
            "status": "PASS",
            "reason": "No minimum experience specified in tender.",
        })

    emd_required = emd_info.get("emd_required")
    emd_amount = _nonnegative_number(emd_info.get("emd_amount"))
    emd_currency = str(emd_info.get("currency") or "INR").upper()
    bidder_currency = str(profile.get("currency") or "INR").upper()
    mse_emd_exempt = emd_info.get("mse_exemption_allowed", False)
    startup_emd_exempt = emd_info.get("startup_exemption_allowed", False)
    emd_quote = str((emd_info.get("source") or {}).get("exact_text") or "").strip()

    if emd_required is True:
        if (is_mse and mse_emd_exempt) or (is_startup and startup_emd_exempt):
            exempt_type = "MSE" if (is_mse and mse_emd_exempt) else "Startup"
            emd_label = (
                f"{emd_amount:,.0f} {emd_currency}"
                if emd_amount is not None
                else f"an unspecified amount in {emd_currency}"
            )
            gates.append({
                "gate": "EMD Capacity",
                "status": "PASS",
                "reason": (
                    f"EMD of {emd_label} required but {exempt_type} exemption applies."
                ),
            })
        elif emd_amount is None or emd_amount <= 0:
            gates.append({
                "gate": "EMD Capacity",
                "status": "CONDITIONAL",
                "reason": "EMD is required but its amount is missing or invalid.",
            })
        elif emd_currency != bidder_currency:
            gates.append({
                "gate": "EMD Capacity",
                "status": "CONDITIONAL",
                "reason": (
                    f"Cannot compare EMD ({emd_currency}) with bidder capacity "
                    f"({bidder_currency}) without a currency conversion."
                ),
            })
        elif bidder_emd_cap is None:
            gates.append({
                "gate": "EMD Capacity", "status": "CONDITIONAL",
                "reason": "Enter the bidder's EMD capacity to compare with the required deposit.",
            })
        elif bidder_emd_cap >= emd_amount:
            gates.append({
                "gate": "EMD Capacity",
                "status": "PASS",
                "reason": (
                    f"Bidder EMD capacity {bidder_emd_cap:,.0f} {bidder_currency} "
                    f">= required {emd_amount:,.0f} {emd_currency}."
                ),
            })
        else:
            gates.append({
                "gate": "EMD Capacity",
                "status": "FAIL",
                "reason": (
                    f"EMD required: {emd_amount:,.0f} {emd_currency}; "
                    f"bidder capacity: {bidder_emd_cap:,.0f} {bidder_currency}. "
                    f"No exemption available."
                ),
            })
    elif (
        emd_required is False
        and (emd_info.get("emd_amount") is None or emd_amount == 0)
        and emd_quote.upper() not in {"", "NOT_FOUND"}
    ):
        gates.append({
            "gate": "EMD Capacity",
            "status": "PASS",
            "reason": "The extracted EMD terms cite a clause and indicate that no deposit is required.",
        })
    else:
        gates.append({
            "gate": "EMD Capacity", "status": "CONDITIONAL",
            "reason": "Check the EMD clause. The extracted terms do not establish whether a deposit is required.",
        })

    states = {
        str(loc.get("state") or "").strip().lower() if isinstance(loc, dict) else ""
        for loc in delivery_locs
    }
    required_states = states - {"", "not_found"}
    missing_states = required_states - bidder_states
    if bidder_states and missing_states:
        gates.append({
            "gate": "Jurisdiction", "status": "FAIL",
            "reason": f"Bidder does not operate in required state(s): {', '.join(sorted(missing_states))}.",
        })
    elif bidder_states and required_states and states == required_states:
        gates.append({
            "gate": "Jurisdiction", "status": "PASS",
            "reason": f"All delivery states covered: {', '.join(sorted(required_states))}.",
        })
    else:
        gates.append({
            "gate": "Jurisdiction",
            "status": "CONDITIONAL",
            "reason": "Check the tender delivery states and the bidder's operating states.",
        })

    required_certs = eligibility.get("required_certifications") or []
    missing_certs = set()
    if required_certs:
        required_set = {c.strip().lower() for c in required_certs if c.strip()}
        missing_certs = required_set - bidder_certs

    scope = result.get("scope_of_work") or {}
    scope_summary = (scope.get("summary") or "").lower() if isinstance(scope, dict) else ""
    boq_text = " ".join(
        (item.get("item_name") or "") + " " + (item.get("category") or "")
        for item in boq_items
        if isinstance(item, dict)
    ).lower()
    combined_text = scope_summary + " " + boq_text

    exclusion_hits = [
        exc for exc in bidder_exclusions
        if exc and exc in combined_text
    ]
    compliance_reasons = []
    if missing_certs:
        compliance_reasons.append(f"Missing certifications: {', '.join(sorted(missing_certs))}.")
    if exclusion_hits:
        compliance_reasons.append(
            f"Tender scope overlaps with bidder exclusions: {', '.join(sorted(exclusion_hits))}."
        )
    compliance_status = "PASS"
    if compliance_reasons:
        compliance_status = "FAIL"
    elif not required_certs:
        compliance_status = "CONDITIONAL"
        compliance_reasons.append("No required certifications were extracted. Check the eligibility clause.")
    elif bidder_exclusions and scope_summary.strip() in {"", "not_found"} and not boq_text.strip():
        compliance_status = "CONDITIONAL"
        compliance_reasons.append("Review the tender scope against the bidder's exclusions.")
    gates.append({
        "gate": "Certification / Exclusion",
        "status": compliance_status,
        "reason": " ".join(compliance_reasons) if compliance_reasons else (
            "Required certifications are held and no bidder exclusions match the tender scope."
        ),
    })

    fail_count = sum(1 for gate in gates if gate["status"] == "FAIL")
    conditional_count = sum(1 for gate in gates if gate["status"] == "CONDITIONAL")

    if fail_count:
        eligibility_status = "DISQUALIFIED"
    elif conditional_count:
        eligibility_status = "CONDITIONAL"
    else:
        eligibility_status = "ELIGIBLE"

    return {
        "eligibility_status": eligibility_status,
        "gate_results": gates,
        "hard_gates_passed": fail_count == 0 and conditional_count == 0,
    }



_SCORING_SYSTEM = (
    "You are a professional business development analyst evaluating tender requirements against a company profile. "
    "Respond ONLY with a valid JSON object. No markdown, no pre-amble, no post-amble."
)

_SCORING_INSTRUCTIONS = (
    "Compare the bidder profile with the tender requirements. Use only supplied facts; do not invent budgets or capabilities.\n\n"
    "COMPANY PROFILE:\n{profile}\n\n"
    "TENDER SUMMARY:\n{tender_summary}\n\n"
    "Return exactly one compact JSON object with these keys:\n"
    "- 'match_score': integer from 0 to 100.\n"
    "- 'cost_feasibility': 'High', 'Medium', 'Low', or 'Unknown'.\n"
    "- 'reasoning': at most two concise sentences, including major risks or missing data.\n"
)


def score_tender_match(
    company_profile: Dict[str, Any],
    tender_result: ExtractionResult | Dict[str, Any],
) -> Dict[str, Any]:
    """
    Two-stage scoring:
      1. Run deterministic hard-gate eligibility checks.
      2. Run LLM strategic scoring (capped at 25 if DISQUALIFIED).
    """
    gate_eval = evaluate_hard_gates(company_profile, tender_result)
    if gate_eval["eligibility_status"] == "CONDITIONAL":
        return {
            **gate_eval,
            "match_score": None,
            "cost_feasibility": "Unknown",
            "reasoning": "Review the flagged eligibility checks before calculating strategic fit.",
        }

    if isinstance(tender_result, ExtractionResult):
        tender_result = tender_result.model_dump()
    try:
        llm_score = _run_llm_scoring(company_profile, tender_result)
    except (ValueError, TimeoutError, RuntimeError) as exc:
        logger.warning("Strategic scoring failed; using hard-gate score: %s", exc)
        gates = gate_eval["gate_results"]
        passed = sum(1 for gate in gates if gate["status"] == "PASS")
        fallback_score = round(100 * passed / len(gates)) if gates else 0
        llm_score = {
            "match_score": fallback_score,
            "cost_feasibility": "Unknown",
            "reasoning": (
                "Strategic model scoring was unavailable. Fallback score reflects "
                f"the hard-gate pass rate ({passed}/{len(gates)} gates passed)."
            ),
        }
    try:
        llm_score["match_score"] = max(0, min(int(llm_score.get("match_score", 0)), 100))
    except (TypeError, ValueError):
        logger.warning("Invalid strategic match score; using hard-gate pass rate.")
        gates = gate_eval["gate_results"]
        passed = sum(1 for gate in gates if gate["status"] == "PASS")
        llm_score["match_score"] = round(100 * passed / len(gates)) if gates else 0

    if gate_eval["eligibility_status"] == "DISQUALIFIED":
        llm_score["match_score"] = min(llm_score["match_score"], 25)
        fail_reasons = [
            g["reason"] for g in gate_eval["gate_results"] if g["status"] == "FAIL"
        ]
        llm_score["reasoning"] = (
            f"DISQUALIFIED — {'; '.join(fail_reasons)} "
            f"Original LLM assessment: {llm_score.get('reasoning', 'N/A')}"
        )

    return {
        **llm_score,
        "eligibility_status": gate_eval["eligibility_status"],
        "gate_results": gate_eval["gate_results"],
        "hard_gates_passed": gate_eval["hard_gates_passed"],
    }


def _run_llm_scoring(
    company_profile: Dict[str, Any],
    tender_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Call the local LLM for strategic match scoring."""
    try:
        llm = load_model()
    except Exception as exc:
        raise RuntimeError(f"LLM unavailable for strategic scoring: {exc}") from exc

    scope = tender_result.get("scope_of_work", {})
    if isinstance(scope, dict):
        summary = scope.get("summary", "")
        deliverables = ", ".join(scope.get("deliverables", [])[:5])
    else:
        summary = ""
        deliverables = ""

    specs = tender_result.get("technical_specifications", [])
    components = ", ".join([s.get("component", "") for s in specs[:10]])

    tender_summary = (
        f"Scope Summary: {summary}\n"
        f"Deliverables: {deliverables}\n"
        f"Key Components: {components}"
    )
    profile_fields = (
        "company_name",
        "sector",
        "currency",
        "avg_annual_turnover_3yr",
        "years_of_experience",
        "is_mse_registered",
        "is_startup_registered",
        "max_emd_capacity",
        "operating_states",
        "certifications",
        "capabilities",
        "exclusions",
    )
    compact_profile = {}
    for key in profile_fields:
        value = company_profile.get(key)
        if isinstance(value, list):
            compact_profile[key] = [str(item)[:160] for item in value[:15]]
        elif isinstance(value, str):
            compact_profile[key] = value[:300]
        elif value is not None:
            compact_profile[key] = value
    profile_text = json.dumps(compact_profile, separators=(",", ":"), ensure_ascii=False)

    prompt_user = (
        _SCORING_INSTRUCTIONS
        .replace("{profile}", profile_text)
        .replace("{tender_summary}", tender_summary)
    )

    prompt = _build_mistral_prompt(_SCORING_SYSTEM, prompt_user)

    try:
        raw = _call_llm(llm, prompt, "Scoring Match", max_tokens=1024)
    except (ValueError, TimeoutError, RuntimeError):
        raise
    repaired = _repair_json(raw)

    try:
        parsed = json.loads(repaired)
        if not isinstance(parsed, dict):
            raise ValueError("LLM scoring response must be a JSON object.")
        return {
            "match_score": parsed.get("match_score", 0),
            "cost_feasibility": parsed.get("cost_feasibility", "Unknown"),
            "reasoning": parsed.get("reasoning", "Could not parse reasoning from LLM output."),
        }
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Could not parse strategic scoring JSON: {exc}") from exc
