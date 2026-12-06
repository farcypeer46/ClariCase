"""Single and bulk intake use this same product → issue orchestration boundary."""
import hashlib
import os
import uuid
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import httpx
from claricase_platform_shared.contracts import PredictResponse
from issue_api.contracts import IssueResult

from src.app.pii import mask
from src.app.settings import production
from src.app.taxonomy import catalog_version, issue_catalog, team_catalog
from src.improved_model_1.predict import predict as local_predict, load_model
from src.safety import SafetyGate
from src.utils.config import ISSUE_VARIANT_MERGES

MAX_TEXT_CHARS = 20000


@lru_cache(maxsize=1)
def local_model():
    return load_model()


def pipeline_name():
    product = "Product API" if os.getenv("CLARICASE_PRODUCT_URL") else "Local SVM"
    issue = "LLM issue service" if os.getenv("CLARICASE_ISSUE_URL") else "SVM issues (local demo)"
    return f"{product} → {issue}"


@lru_cache(maxsize=1)
def local_version():
    path = Path(__file__).resolve().parents[2] / "docs/metrics/improved_model_1/model.joblib"
    if not path.exists():
        return "unavailable"
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _post(url, endpoint, payload):
    token = os.getenv("CLARICASE_SERVICE_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=45, follow_redirects=False) as client:
        response = client.post(url.rstrip("/") + endpoint, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()


def retry_issue(text, prediction, *, request_id=None):
    """Repeat only issue classification, retaining the existing team prediction."""
    result = deepcopy(prediction)
    team = result["predicted_team_id"]
    if team not in team_catalog():
        raise ValueError("Unknown team")
    text = mask(text.strip())
    rid = request_id or str(uuid.uuid4())
    result.update(request_id=rid, issue_top_k=[], route="review", canonical_issue_ids={})
    try:
        issue_url = os.getenv("CLARICASE_ISSUE_URL", "")
        if not issue_url:
            raise ValueError("Issue service is not configured")
        issue = IssueResult.model_validate(_post(issue_url, "/classify-issue",
                  {"text": text, "team": team, "request_id": rid}))
        if issue.request_id != rid or issue.team != team:
            raise ValueError("Issue service correlation mismatch")
        for iid in issue.candidate_issue_ids + ([issue.issue_id] if issue.issue_id else []):
            if iid not in issue_catalog() or issue_catalog()[iid]["team_id"] != team:
                raise ValueError("Issue outside selected product")
        if any(quote not in text for quote in issue.evidence):
            raise ValueError("Unsupported evidence")
        result["issue_result"] = issue.model_dump()
        if issue.issue_id:
            result["issue_top_k"] = [{"issue_id": issue.issue_id,
                "issue_label": issue_catalog()[issue.issue_id]["label"], "confidence": None}]
            result["canonical_issue_ids"] = {issue.issue_id: ISSUE_VARIANT_MERGES.get(issue.issue_id, issue.issue_id)}
    except (httpx.HTTPError, ValueError):
        result["issue_result"] = {"status": "unavailable", "review_required": True,
                                  "reason": "Issue classification unavailable; specialist review required."}
    return result


def predict(text, model=None):
    text = text.strip()
    if len(text.split()) < 5 or len(text) > MAX_TEXT_CHARS:
        raise ValueError("Use 5 or more words and at most 20,000 characters")
    text = mask(text)
    product_url = os.getenv("CLARICASE_PRODUCT_URL", "")
    issue_url = os.getenv("CLARICASE_ISSUE_URL", "")
    if production() and (not product_url or not issue_url):
        raise RuntimeError("Production requires product and issue services")
    rid = str(uuid.uuid4())
    names = team_catalog()
    if product_url:
        response = PredictResponse.model_validate(_post(product_url, "/predict", {"text": text, "request_id": rid}))
        if response.request_id != rid or response.team not in names:
            raise ValueError("Invalid product service correlation or team")
        probs = response.team_probs or {response.team: response.team_confidence}
        top = [{"team_id": t, "team_name": names[t], "confidence": p}
               for t, p in sorted(probs.items(), key=lambda item: -item[1]) if t in names]
        # The final team's score need not be the highest base-model probability.
        top = [{"team_id": response.team, "team_name": names[response.team],
                "confidence": response.team_confidence}] + [t for t in top if t["team_id"] != response.team]
        result = {"predicted_team_id": response.team, "predicted_team_name": names[response.team],
                  "confidence": response.team_confidence, "top_k": top[:3],
                  "issue_top_k": [], "route": "auto" if response.auto_route else "review",
                  "model_name": response.model_name, "model_version": response.model_version}
        for item in response.top_issues:
            entry = issue_catalog().get(item.issue)
            if entry and entry["team_id"] == response.team:
                result["issue_top_k"].append({"issue_id": item.issue, "issue_label": entry["label"], "confidence": item.prob})
    else:
        result = local_predict(text, model=model if model is not None else local_model())
        result["model_version"] = local_version()
    # IDs, display names and product membership come from the same catalog.
    for issue in result["issue_top_k"]:
        entry = issue_catalog().get(issue["issue_id"])
        if not entry or entry["team_id"] != result["predicted_team_id"]:
            raise ValueError("Model returned an issue outside its product")
        issue["issue_label"] = entry["label"]
    result.update(request_id=rid, pipeline=pipeline_name(), catalog_version=catalog_version())
    if issue_url:
        # Never silently replace a failed LLM decision with a confident SVM issue.
        result = retry_issue(text, result, request_id=rid)
    # Flag language for specialist review; never use an LLM to decide whether a
    # customer's allegation is true, or reject a complaint merely for profanity.
    screening = SafetyGate().screen(text)
    result["review_flags"] = list(screening.categories)
    if screening.categories:
        result["route"] = "review"
    result["canonical_issue_ids"] = {
        i["issue_id"]: ISSUE_VARIANT_MERGES.get(i["issue_id"], i["issue_id"])
        for i in result["issue_top_k"]}
    return result
