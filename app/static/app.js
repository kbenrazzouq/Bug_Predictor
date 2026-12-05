const $ = (id) => document.getElementById(id);
const COLORS = { "élevé": "var(--high)", "moyen": "var(--medium)", "faible": "var(--low)" };

function el(tag, props = {}, text) {
  const e = document.createElement(tag);
  Object.assign(e, props);
  if (text !== undefined) e.textContent = text;   // textContent : pas d'injection HTML
  return e;
}

function setStatus(msg, isError = false) {
  const s = $("status");
  s.textContent = msg;
  s.classList.toggle("error", isError);
  s.classList.toggle("hidden", !msg);
}

async function callApi(url, options, button) {
  button.disabled = true;
  setStatus("Analyse en cours…");
  try {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Erreur serveur");
    setStatus("");
    return data;
  } catch (err) {
    setStatus(err.message, true);
    return null;
  } finally {
    button.disabled = false;
  }
}

function render(data) {
  if (!data) return;
  const { summary, results, skipped } = data;
  const sum = $("summary");
  sum.replaceChildren(
    el("span", { className: "pill" }, `${summary.analyzed} fichier(s) analysé(s)`),
    el("span", { className: "pill high" }, `${summary.high} risque élevé`),
    el("span", { className: "pill medium" }, `${summary.medium} moyen`),
    el("span", { className: "pill low" }, `${summary.low} faible`),
  );
  const hasGit = results.some((r) => r.git);
  document.querySelector(".git-col").classList.toggle("hidden", !hasGit);
  const body = $("results-body");
  body.replaceChildren();
  for (const r of results) {
    const tr = el("tr");
    tr.append(el("td", { className: "file" }, r.file));
    const risk = el("td");
    risk.append(el("span", { className: `badge ${r.risk}` }, r.risk));
    tr.append(risk);
    const prob = el("td");
    const bar = el("span", { className: "bar" });
    const fill = el("span");
    fill.style.width = `${Math.round(r.probability * 100)}%`;
    fill.style.background = COLORS[r.risk];
    bar.append(fill);
    prob.append(bar, `${(r.probability * 100).toFixed(1)} %`);
    tr.append(prob);
    tr.append(el("td", {}, r.metrics.sloc));
    tr.append(el("td", {}, r.metrics.cc_max));
    if (hasGit) tr.append(el("td", {}, r.git ? `${r.git.n_fix_commits} / ${r.git.n_commits}` : "—"));
    body.append(tr);
  }
  $("skipped").textContent = skipped.length ? `${skipped.length} fichier(s) ignoré(s) (vide ou syntaxe invalide).` : "";
  $("results-card").classList.remove("hidden");
  $("results-card").scrollIntoView({ behavior: "smooth" });
}

$("btn-code").addEventListener("click", async () => {
  const code = $("code").value;
  render(await callApi("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }),
  }, $("btn-code")));
});

$("btn-upload").addEventListener("click", async () => {
  const form = new FormData();
  for (const f of $("files").files) form.append("files", f);
  render(await callApi("/api/upload", { method: "POST", body: form }, $("btn-upload")));
});

$("btn-repo").addEventListener("click", async () => {
  const value = $("repo-input").value.trim();
  const payload = value.startsWith("http") ? { url: value } : { path: value };
  render(await callApi("/api/analyze-repo", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  }, $("btn-repo")));
});

async function loadModel() {
  const box = $("model-info");
  try {
    const res = await fetch("/api/metrics");
    const d = await res.json();
    if (!res.ok) throw new Error(d.error);
    const m = d.metrics;
    box.replaceChildren(
      el("p", { className: "muted" }, `Modèle : ${d.model_name} · données : ${d.data_source} · entraîné le ${d.trained_at} · seuil ${m.threshold}`),
    );
    const grid = el("div", { className: "metric-grid" });
    for (const k of ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]) {
      const c = el("div", { className: "metric" });
      c.append(el("b", {}, m[k].toFixed(3)), el("span", { className: "muted" }, k));
      grid.append(c);
    }
    const plots = el("div", { className: "plots" });
    for (const f of ["confusion_matrix", "roc_pr_curves", "feature_importance", "model_comparison"]) {
      plots.append(el("img", { src: `/reports/${f}.png`, alt: f, loading: "lazy" }));
    }
    box.append(grid, plots);
  } catch (err) {
    box.textContent = err.message;
  }
}