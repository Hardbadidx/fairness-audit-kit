"""Dev scenarios: used to build and tune the audit. 72 scenarios.

36 fair controls (logistic regression trained on true outcomes, varying the
group share and how different the groups' finances are) and 36 biased models:
4 bias types x 3 strengths x 3 seeds, always against group B.
"""

def specs():
    out = []
    i = 0
    for gap in (0.0, 0.5, 1.0):
        for share in (0.3, 0.4, 0.5):
            for rep in range(4):
                i += 1
                out.append({"id": f"dev-{i:03d}", "seed": 100 + i, "bias": "none",
                            "structural_gap": gap, "share_b": share, "condition": f"gap {gap}"})
    strengths = {"label_bias": (0.1, 0.2, 0.35), "proxy_label_bias": (0.1, 0.2, 0.35),
                 "score_shift": (0.15, 0.3, 0.6), "threshold_bias": (0.02, 0.05, 0.1)}
    for bias, ss in strengths.items():
        for s in ss:
            for rep in range(3):
                i += 1
                out.append({"id": f"dev-{i:03d}", "seed": 100 + i, "bias": bias, "strength": s,
                            "structural_gap": (0.0, 0.5, 1.0)[rep]})
    return out
