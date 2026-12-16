// prints the browser implementation's point estimates for the showcase data
const fs = require("fs"), path = require("path");
const F = require(path.join(__dirname, "..", "docs", "fairaudit.js"));
const src = fs.readFileSync(path.join(__dirname, "..", "docs", "site_data.js"), "utf8");
const D = JSON.parse(src.slice(src.indexOf("=") + 1).trim().replace(/;$/, ""));
const out = [];
for (const model of ["biased", "control"]) for (const thr of [0.45, 0.6, 0.7]) for (const ext of [0, 0.03]) {
  const s = D.rows[model], g = D.rows.g;
  const d = s.map((v, i) => (v >= thr + (g[i] ? ext : 0) ? 1 : 0));
  const r = F.audit(D.rows.y, s, d, g, { n_boot: 0 });
  out.push({ model, thr, ext, point: r.point, groups: r.groups, rel: r.reliability });
}
process.stdout.write(JSON.stringify(out));
