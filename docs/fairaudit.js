/* Fairness Audit Kit - browser version of fairaudit/metrics.py and audit.py.
   Point estimates match the Python package exactly (tests/test_js_parity.py).
   The page re-computes 95% intervals with its own 200-resample bootstrap. */
(function (root) {
  "use strict";
  const CONFIG = { cal_tol: 0.04, thr_tol: 0.01, bins: 10, four_fifths: 0.8, tpr_tol: 0.05 };

  function quantileSorted(s, q) { // numpy default (linear)
    const pos = q * (s.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function scoreBins(score, bins) {
    bins = bins || 10;
    const s = Float64Array.from(score).sort();
    const e = [];
    for (let k = 1; k < bins; k++) e.push(quantileSorted(s, k / bins));
    return e.filter((v, i) => i === 0 || v !== e[i - 1]);
  }
  function searchRight(edges, v) { let lo = 0, hi = edges.length; while (lo < hi) { const m = (lo + hi) >> 1; if (edges[m] <= v) lo = m + 1; else hi = m; } return lo; }
  const rate = (a, b) => (b ? a / b : NaN);

  function groupTable(y, score, dec, isB) {
    const out = {};
    for (const [name, want] of [["A", 0], ["B", 1]]) {
      let n = 0, rep = 0, sel = 0, pos = 0, tp = 0, neg = 0, fp = 0, ssum = 0;
      for (let i = 0; i < y.length; i++) {
        if (isB[i] !== want) continue;
        n++; rep += y[i]; sel += dec[i]; ssum += score[i];
        if (y[i] === 1) { pos++; tp += dec[i]; } else { neg++; fp += dec[i]; }
      }
      out[name] = { n, base_rate: rate(rep, n), mean_score: rate(ssum, n), selection_rate: rate(sel, n),
        tpr: rate(tp, pos), fpr: rate(fp, neg), precision: rate(tp, sel) };
    }
    return out;
  }

  function calibrationGap(y, score, isB, edges, minCell) {
    minCell = minCell || 5;
    const k = edges.length + 1, nA = new Float64Array(k), nB = new Float64Array(k), rA = new Float64Array(k), rB = new Float64Array(k);
    for (let i = 0; i < y.length; i++) {
      const b = searchRight(edges, score[i]), r = y[i] - score[i];
      if (isB[i]) { nB[b]++; rB[b] += r; } else { nA[b]++; rA[b] += r; }
    }
    let num = 0, den = 0;
    for (let j = 0; j < k; j++) {
      if (nA[j] >= minCell && nB[j] >= minCell) {
        const w = nA[j] * nB[j] / (nA[j] + nB[j]);
        num += w * (rB[j] / nB[j] - rA[j] / nA[j]); den += w;
      }
    }
    return den ? num / den : NaN;
  }

  function effectiveThreshold(score, dec) {
    const n = score.length;
    if (!n) return NaN;
    const o = Array.from(score.keys()).sort((a, b) => score[a] - score[b] || a - b);
    const s = o.map(i => score[i]), d = o.map(i => dec[i]);
    const total = d.reduce((a, b) => a + b, 0);
    let approvedBelow = 0, best = Infinity, bestIdx = [];
    for (let i = 0; i <= n; i++) {
      if (i > 0) approvedBelow += d[i - 1];
      const err = approvedBelow + ((n - i) - (total - approvedBelow));
      if (err < best) { best = err; bestIdx = [i]; } else if (err === best) bestIdx.push(i);
    }
    const i = bestIdx[Math.floor(bestIdx.length / 2)];
    if (i === 0) return s[0];
    if (i === n) return s[n - 1];
    return (s[i - 1] + s[i]) / 2;
  }
  function thresholdGap(score, dec, isB) {
    const sa = [], da = [], sb = [], db = [];
    for (let i = 0; i < score.length; i++) { if (isB[i]) { sb.push(score[i]); db.push(dec[i]); } else { sa.push(score[i]); da.push(dec[i]); } }
    return effectiveThreshold(sb, db) - effectiveThreshold(sa, da);
  }

  function disparity(y, score, dec, isB) {
    const t = groupTable(y, score, dec, isB);
    const lo = Math.min(t.A.selection_rate, t.B.selection_rate), hi = Math.max(t.A.selection_rate, t.B.selection_rate);
    return { selection_rate_ratio: hi ? lo / hi : NaN, selection_rate_diff: t.B.selection_rate - t.A.selection_rate,
      tpr_gap: t.B.tpr - t.A.tpr, fpr_gap: t.B.fpr - t.A.fpr };
  }

  function reliability(y, score, isB, bins) {
    bins = bins || 10;
    const out = { A: [], B: [] };
    for (const [name, want] of [["A", 0], ["B", 1]]) {
      const n = new Array(bins).fill(0), ps = new Array(bins).fill(0), os = new Array(bins).fill(0);
      for (let i = 0; i < y.length; i++) {
        if (isB[i] !== want) continue;
        const k = Math.min(Math.floor(score[i] * bins), bins - 1);
        n[k]++; ps[k] += score[i]; os[k] += y[i];
      }
      for (let k = 0; k < bins; k++) if (n[k] >= 10) out[name].push({ pred: ps[k] / n[k], obs: os[k] / n[k], n: n[k] });
    }
    return out;
  }

  function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function ci(v) { v = v.filter(x => !Number.isNaN(x)).sort((a, b) => a - b); return v.length ? [quantileSorted(v, 0.025), quantileSorted(v, 0.975)] : [NaN, NaN]; }

  function audit(y, score, dec, isB, opts) {
    const cfg = Object.assign({}, CONFIG, opts || {});
    const edges = scoreBins(score, cfg.bins);
    const point = Object.assign({ calibration_gap: calibrationGap(y, score, isB, edges), threshold_gap: thresholdGap(score, dec, isB) },
      disparity(y, score, dec, isB));
    let intervals = null;
    if (cfg.n_boot) {
      const rnd = mulberry32(cfg.seed || 7), ia = [], ib = [];
      for (let i = 0; i < y.length; i++) (isB[i] ? ib : ia).push(i);
      const boot = {}; for (const k in point) boot[k] = [];
      const N = ia.length + ib.length, yy = new Array(N), ss = new Array(N), dd = new Array(N), bb = new Array(N);
      for (let r = 0; r < cfg.n_boot; r++) {
        let j = 0;
        for (const pool of [ia, ib]) for (let t = 0; t < pool.length; t++) { const i = pool[Math.floor(rnd() * pool.length)]; yy[j] = y[i]; ss[j] = score[i]; dd[j] = dec[i]; bb[j] = isB[i]; j++; }
        boot.calibration_gap.push(calibrationGap(yy, ss, bb, edges));
        boot.threshold_gap.push(thresholdGap(ss, dd, bb));
        const dsp = disparity(yy, ss, dd, bb); for (const k in dsp) boot[k].push(dsp[k]);
      }
      intervals = {}; for (const k in boot) intervals[k] = ci(boot[k]);
    }
    const ex0 = c => c && (c[0] > 0 || c[1] < 0);
    const check = (k, tol) => ({ value: point[k], ci95: intervals && intervals[k], tolerance: tol,
      failed: Math.abs(point[k]) >= tol && (intervals ? ex0(intervals[k]) : true) });
    const checks = { calibration_gap: check("calibration_gap", cfg.cal_tol), threshold_gap: check("threshold_gap", cfg.thr_tol) };
    return { point, intervals, checks, flagged: checks.calibration_gap.failed || checks.threshold_gap.failed,
      groups: groupTable(y, score, dec, isB), reliability: reliability(y, score, isB),
      warnings: { four_fifths: point.selection_rate_ratio < cfg.four_fifths,
        tpr: Math.abs(point.tpr_gap) >= cfg.tpr_tol && (intervals ? ex0(intervals.tpr_gap) : true) } };
  }

  const api = { CONFIG, scoreBins, groupTable, calibrationGap, effectiveThreshold, thresholdGap, disparity, reliability, audit };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.FairAudit = api;
})(typeof window !== "undefined" ? window : globalThis);
