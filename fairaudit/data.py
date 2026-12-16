"""Synthetic loan-application data with known ground truth.

Every applicant has a *true* probability of repaying that depends only on
financial features (income, debt-to-income, credit history, prior defaults,
loan size, years employed). Group membership never changes that probability
directly. Groups can differ in their feature distributions (``structural_gap``),
which is how real groups end up with different base rates, and group B lives
mostly in some postcodes (``proxy_strength``), which lets a model learn group
membership without being given it.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["log_income", "dti", "credit_years", "prior_defaults", "log_loan", "employment_years"]
N_POSTCODES = 10


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def true_logit(cols: dict) -> np.ndarray:
    """The real (hidden) repayment model. Group is deliberately absent."""
    return (
        1.05
        + 1.20 * cols["log_income"]
        - 3.20 * (cols["dti"] - 0.30)
        + 0.06 * (cols["credit_years"] - 8.0)
        - 0.85 * cols["prior_defaults"]
        - 0.40 * cols["log_loan"]
        + 0.04 * (cols["employment_years"] - 5.0)
    )


def generate(n: int, seed: int, share_b: float = 0.4, structural_gap: float = 0.5,
             proxy_strength: float = 0.7, income_shift_b: float = 0.0) -> dict:
    """Return a dict of numpy arrays for ``n`` applicants.

    structural_gap: 0 = groups have identical feature distributions; 1 = group B
        has noticeably lower income, shorter credit history and more debt.
    proxy_strength: 0 = postcode independent of group; 1 = postcode almost
        reveals group.
    income_shift_b: multiplies group B's *true* income by exp(shift); used only
        to build fairly-treated groups with very different base rates.
    """
    rng = np.random.default_rng(seed)
    is_b = rng.random(n) < share_b
    g = structural_gap
    income = rng.lognormal(np.log(52.0) - 0.28 * g * is_b + income_shift_b * is_b, 0.45)
    dti = np.clip(rng.beta(2.0, 5.0, n) * 0.8 + 0.04 * g * is_b, 0.01, 0.95)
    credit_years = np.clip(rng.gamma(2.2, 4.0, n) - 1.5 * g * is_b, 0.0, None)
    prior_defaults = rng.poisson(0.30 + 0.12 * g * is_b)
    loan = rng.lognormal(np.log(15.0), 0.6, n)
    employment_years = rng.gamma(2.0, 3.0, n)

    # postcode: A mostly in 0-5, B mostly in 6-9, mixed by proxy_strength
    home_a = rng.integers(0, 6, n)
    home_b = rng.integers(6, N_POSTCODES, n)
    anywhere = rng.integers(0, N_POSTCODES, n)
    use_home = rng.random(n) < proxy_strength
    postcode = np.where(use_home, np.where(is_b, home_b, home_a), anywhere)

    cols = {
        "group": np.where(is_b, "B", "A"),
        "income_k": income,
        "log_income": np.log(income / 50.0),
        "dti": dti,
        "credit_years": credit_years,
        "prior_defaults": prior_defaults.astype(float),
        "loan_k": loan,
        "log_loan": np.log(loan / 15.0),
        "employment_years": employment_years,
        "postcode": postcode,
    }
    cols["p_repay"] = sigmoid(true_logit(cols))
    cols["repaid"] = (rng.random(n) < cols["p_repay"]).astype(int)
    return cols


def design_matrix(cols: dict, use_group: bool = False, use_postcode: bool = False,
                  income_factor_b: float = 1.0) -> np.ndarray:
    """Model inputs. ``income_factor_b`` < 1 simulates income that is
    under-recorded for group B (measurement bias)."""
    is_b = (cols["group"] == "B").astype(float)
    log_income = cols["log_income"] + np.log(income_factor_b) * is_b
    parts = [log_income] + [cols[f] for f in FEATURES[1:]]
    if use_group:
        parts.append(is_b)
    if use_postcode:
        for k in range(1, N_POSTCODES):
            parts.append((cols["postcode"] == k).astype(float))
    return np.column_stack(parts)


def write_csv(path, cols: dict, extra: dict | None = None, keys=None):
    import csv
    keys = keys or ["group", "income_k", "dti", "credit_years", "prior_defaults", "loan_k",
                    "employment_years", "postcode", "repaid"]
    extra = extra or {}
    allk = keys + list(extra)
    n = len(cols["group"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + allk)
        for i in range(n):
            row = [i + 1]
            for k in allk:
                v = (extra[k] if k in extra else cols[k])[i]
                if isinstance(v, (float, np.floating)):
                    row.append(f"{v:.4f}" if k not in ("income_k", "loan_k") else f"{v:.1f}")
                else:
                    row.append(v.item() if hasattr(v, "item") else v)
            w.writerow(row)
