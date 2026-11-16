"""Translate recommended estimation scenarios into the installed inference API."""

from __future__ import annotations

from ..results import ModelCandidate


def build_candidates(data, ranking, rule, online, config):
    online = online or {}
    cases = list(dict.fromkeys(
        ["linear_fixed", "nonlinear_fixed"]
        + rule["recommended_estimation_cases"]
        + online.get("recommended_estimation_cases", [])
    ))
    forms = list(dict.fromkeys(
        ["linear"] + rule["time_form_recommendation"]["recommended_time_forms"]
        + online.get("time_form_recommendation", {}).get("recommended_time_forms", [])
    ))
    if any(case.startswith("nonlinear_") for case in cases) and not set(forms) & {"power", "exp"}:
        forms.extend(["power", "exp"])
    candidates, excluded = [], []
    enough_whdp_points = bool((data.increments.groupby("unit", sort=False).size() >= 5).any())
    for row in ranking.to_dict("records"):
        if not row["included"]:
            continue
        model = row["model"]
        for case in cases:
            effect = "none" if case.endswith("_fixed") else case.rsplit("_RE_", 1)[1]
            allowed = {"none", "eta", "lambda", "both"}
            if config.candidate_random_effect_scope == "none":
                allowed = {"none"}
            elif config.candidate_random_effect_scope == "eta_only":
                allowed = {"none", "eta"}
            elif config.candidate_random_effect_scope == "lambda_only":
                allowed = {"none", "lambda"}
            case_forms = ["linear"] if case.startswith("linear_") else [form for form in forms if form != "linear"]
            for form in case_forms:
                reason = ""
                if effect not in allowed:
                    reason = "The random-effect configuration conflicts with the explicit user scope."
                elif model == "WHDP" and effect != "none":
                    reason = "WHDP supports fixed effects only."
                elif effect != "none" and data.n_units < 2:
                    reason = "Random effects require at least two observed units."
                elif model == "WHDP" and form != "linear" and not enough_whdp_points:
                    reason = "WHDP time profiling requires at least five positive-time observations in an eligible unit."
                if reason:
                    excluded.append({"model": model, "case": case, "time_form": form, "reason": reason})
                    continue
                distributions = online.get("random_effect_recommendation", {})
                eta_dist = distributions.get("eta", {}).get("default_distribution", "normal" if model == "WP" else "gamma") if effect in {"eta", "both"} else None
                lambda_dist = distributions.get("lambda", {}).get("default_distribution", "gamma") if effect in {"lambda", "both"} else None
                if model == "WP" and eta_dist not in {None, "normal"} and data.increments["increment"].sum() <= 0:
                    excluded.append({"model": model, "case": case, "time_form": form, "reason": "A positive-support WP rate effect requires a positive initial drift."})
                    continue
                candidate = ModelCandidate(model, form, effect, eta_dist, lambda_dist)
                if candidate not in candidates:
                    candidates.append(candidate)
    return candidates, {"requested_cases": cases, "time_forms": forms, "excluded_configurations": excluded}
