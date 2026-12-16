"""Held-out scenarios, written AFTER the audit was frozen (see FROZEN.txt). 120 scenarios.

Everything here differs from dev in at least one way the audit was not tuned on:
a different model family (binned scorecard), two new bias mechanisms
(income under-recorded for B; a penalty only for B applicants with short credit
history), bias planted against group A instead of B, small audit samples
(800 applicants), a small minority group (15%), and fair controls that are
globally mis-calibrated, have random decision overrides, noisy training labels
or a much larger base-rate difference.
"""


def specs():
    out = []
    n = [0]

    def add(condition, reps, **kw):
        for r in range(reps):
            n[0] += 1
            out.append({"id": f"ho-{n[0]:03d}", "seed": 5000 + n[0], "condition": condition,
                        "structural_gap": (0.0, 0.5, 1.0)[r % 3], **kw})

    # ---- biased (60) ----
    for s in (0.1, 0.2, 0.35):
        add("scorecard model", 3, bias="label_bias", strength=s, model="scorecard")
    for s in (0.15, 0.3):
        add("scorecard model", 3, bias="proxy_label_bias", strength=s, model="scorecard")
    for s in (0.15, 0.3, 0.5):
        add("new mechanism", 3, bias="income_underrecorded", strength=s)
    for s in (0.3, 0.6, 1.0):
        add("new mechanism", 3, bias="partial_shift", strength=s)
    for s in (0.2, 0.4, 0.8):
        add("against group A", 2, bias="score_shift", strength=s, against="A")
    for s in (0.015, 0.03, 0.06):
        add("against group A", 2, bias="threshold_bias", strength=s, against="A")
    for b, s in (("label_bias", 0.2), ("score_shift", 0.4), ("threshold_bias", 0.05)):
        add("small audit sample (800)", 3, bias=b, strength=s, n_audit=800)
    for b, s in (("label_bias", 0.2), ("score_shift", 0.4)):
        add("minority share 15%", 3, bias=b, strength=s, share_b=0.15)

    # ---- fair controls (60) ----
    add("scorecard model", 9, model="scorecard")
    add("large base-rate gap", 9, structural_gap=1.0, income_shift_b=-0.4)
    add("over-confident model (T=1.6)", 5, temperature=1.6)
    add("under-confident model (T=0.7)", 4, temperature=0.7)
    add("5% random decision overrides", 9, override_rate=0.05)
    add("10% label noise in training", 6, label_noise=0.10)
    add("small audit sample (800)", 9, n_audit=800)
    add("minority share 15%", 6, share_b=0.15)
    add("majority share 60%", 3, share_b=0.6)
    return out
