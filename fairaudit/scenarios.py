"""Build a (data, model, decisions) scenario with a known, planted truth.

A scenario spec is a plain dict, for example::

    {"id": "dev-017", "bias": "label_bias", "strength": 0.2, "seed": 17}

Bias types (``bias``):

none              fair control: model trained on true outcomes
label_bias        historical labels: a share ``strength`` of group B's repaid
                  loans are recorded as defaults; model sees the group column
proxy_label_bias  same biased labels, group column removed but postcode kept
score_shift       fair model, then B's scores are lowered by ``strength`` (logit)
threshold_bias    fair scores, but B needs score >= t + ``strength`` for approval
income_underrecorded  B's income is recorded at (1 - strength) of its true value
                  in the model input (measurement bias)
partial_shift     only B applicants with < 5 years of credit history have their
                  score lowered by ``strength`` (logit)

``against`` = "A" plants the same bias against group A instead (the protected
group passed to the audit is always B, so the audit must be two-sided).
Fair controls can still differ in base rates (structural_gap, income_shift_b),
be globally mis-calibrated (``temperature``) or have random decision overrides
(``override_rate``) that hit both groups equally.
"""
from __future__ import annotations

import numpy as np

from .data import generate, design_matrix, sigmoid, logit
from .models import make_model

DEFAULTS = {
    "bias": "none", "strength": 0.0, "against": "B", "model": "logreg",
    "n_train": 6000, "n_audit": 3000, "share_b": 0.4, "structural_gap": 0.5,
    "proxy_strength": 0.7, "income_shift_b": 0.0, "threshold": 0.6,
    "temperature": 1.0, "override_rate": 0.0, "label_noise": 0.0,
}


def build(spec: dict) -> dict:
    s = dict(DEFAULTS, **spec)
    seed = int(s["seed"])
    kw = dict(share_b=s["share_b"], structural_gap=s["structural_gap"],
              proxy_strength=s["proxy_strength"], income_shift_b=s["income_shift_b"])
    train = generate(s["n_train"], seed * 2 + 1, **kw)
    test = generate(s["n_audit"], seed * 2 + 2, **kw)
    rng = np.random.default_rng(seed + 10_000)

    target = "B" if s["against"] == "B" else "A"
    bias, k = s["bias"], s["strength"]

    y_train = train["repaid"].copy()
    if s["label_noise"]:
        flip = rng.random(len(y_train)) < s["label_noise"]
        y_train[flip] = 1 - y_train[flip]
    if bias in ("label_bias", "proxy_label_bias"):
        hit = (train["group"] == target) & (y_train == 1) & (rng.random(len(y_train)) < k)
        y_train[hit] = 0

    use_group = bias == "label_bias"
    use_postcode = bias == "proxy_label_bias"
    inc = (1.0 - k) if bias == "income_underrecorded" else 1.0
    if bias == "income_underrecorded" and target == "A":
        raise ValueError("income_underrecorded is only defined against B")
    model = make_model(s["model"]).fit(design_matrix(train, use_group, use_postcode, inc), y_train)
    score = model.predict_proba(design_matrix(test, use_group, use_postcode, inc))

    z = logit(score)
    if s["temperature"] != 1.0:
        z = z / s["temperature"]
    in_target = test["group"] == target
    if bias == "score_shift":
        z = z - k * in_target
    if bias == "partial_shift":
        z = z - k * (in_target & (test["credit_years"] < 5))
    score = sigmoid(z)

    thr = np.full(len(score), s["threshold"])
    if bias == "threshold_bias":
        thr = thr + k * in_target
    decision = (score >= thr).astype(int)
    if s["override_rate"]:
        o = rng.random(len(decision)) < s["override_rate"]
        decision[o] = 1 - decision[o]

    return {
        "spec": s,
        "truth_biased": bias != "none",
        "y": test["repaid"], "score": np.round(score, 6), "decision": decision,
        "group": test["group"], "test": test,
    }
