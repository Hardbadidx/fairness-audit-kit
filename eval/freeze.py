"""Record SHA-256 hashes of the files that decide the audit result.

Run once, after tuning on dev and before the held-out scenarios were written.
tests/test_reproduce.py checks the hashes still match.
"""
import datetime
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = ["fairaudit/data.py", "fairaudit/models.py", "fairaudit/metrics.py",
          "fairaudit/audit.py", "fairaudit/scenarios.py"]


def digest(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


if __name__ == "__main__":
    lines = [f"Frozen at {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} "
             "after tuning on the 72 dev scenarios (cal_tol 0.04, thr_tol 0.01).",
             "The held-out scenarios (eval/holdout_scenarios.py) were written after this point and run once.", ""]
    lines += [f"{digest(p)}  {p}" for p in FROZEN]
    with open(os.path.join(ROOT, "eval", "FROZEN.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
