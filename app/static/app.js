// Zero-Trust Fraud Detection — dashboard logic
const $ = (sel) => document.querySelector(sel);

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r.json();
}

// Friendly labels for the exposed model fields.
const LABELS = {
  TransactionAmt: "Transaction amount ($)",
  ProductCD: "Product code",
  card4: "Card network",
  card6: "Card type",
  P_emaildomain: "Purchaser email domain",
  R_emaildomain: "Recipient email domain",
  DeviceType: "Device type",
  addr1: "Billing region code",
  dist1: "Distance metric",
  C1: "Address count (C1)",
  C13: "Card activity (C13)",
  D1: "Days since first txn (D1)",
};

let SCHEMA = null;

async function buildForm() {
  SCHEMA = await getJSON("/api/schema");
  $("#model-tag").textContent = "Model · " + (SCHEMA.best_model || "—");
  const box = $("#form-fields");
  box.innerHTML = "";

  SCHEMA.key_fields.forEach((f) => {
    const choices = SCHEMA.categorical_choices[f];
    const wrap = document.createElement("div");
    wrap.className = "field";
    const label = document.createElement("label");
    label.textContent = LABELS[f] || f;
    wrap.appendChild(label);

    let input;
    if (choices && choices.length) {
      input = document.createElement("select");
      choices.forEach((c) => {
        const o = document.createElement("option");
        o.value = c; o.textContent = c; input.appendChild(o);
      });
    } else {
      input = document.createElement("input");
      input.type = "number"; input.step = "any";
      const def = SCHEMA.defaults[f];
      if (def !== null && def !== undefined) input.value = def;
    }
    input.name = f;
    wrap.appendChild(input);
    box.appendChild(wrap);
  });
}

async function score(evt) {
  evt.preventDefault();
  const fields = {};
  new FormData(evt.target).forEach((v, k) => (fields[k] = v));

  const btn = $("#score-btn");
  btn.textContent = "Evaluating…"; btn.disabled = true;
  try {
    const res = await getJSON("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fields }),
    });
    renderResult(res);
  } catch (e) {
    alert("Prediction failed: " + e.message);
  } finally {
    btn.textContent = "Evaluate"; btn.disabled = false;
  }
}

function renderResult(res) {
  $("#result").classList.remove("hidden");

  const color = res.risk_band === "LOW" ? "#1f9d5b"
    : res.risk_band === "MEDIUM" ? "#c1873a" : "#b23b2e";
  const gauge = $(".gauge");
  gauge.style.setProperty("--pct", res.trust_score);
  gauge.style.setProperty("--gcolor", color);
  $("#trust-score").textContent = Math.round(res.trust_score);

  const band = $("#risk-band");
  band.textContent = res.risk_band + " RISK";
  band.className = "pill " + res.risk_band;

  $("#fraud-prob").textContent = (res.fraud_probability * 100).toFixed(1) + "%";
  $("#action").textContent = res.recommended_action;
  $("#threshold").textContent = res.threshold;

  const exp = $("#explanation");
  exp.innerHTML = "";
  const max = Math.max(...res.explanation.map((e) => e.impact), 1e-6);
  res.explanation.forEach((e) => {
    const row = document.createElement("div");
    row.className = "exp-row " + (e.up ? "up" : "down");
    row.innerHTML = `
      <span class="exp-reason">${e.reason}</span>
      <span class="exp-tag">${e.up ? "↑ raises" : "↓ lowers"}</span>
      <span class="exp-track"><i style="width:${(e.impact / max) * 100}%"></i></span>`;
    exp.appendChild(row);
  });
}

async function loadBenchmark() {
  try {
    const data = await getJSON("/api/benchmark");
    const tbody = $("#benchmark-table tbody");
    tbody.innerHTML = "";
    data.results.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.model === data.best_model) tr.className = "best";
      const flag = r.model === data.best_model ? '<span class="tag-best">Best</span>' : "";
      tr.innerHTML = `
        <td>${r.model}${flag}</td>
        <td>${r.roc_auc.toFixed(3)}</td><td>${r.recall.toFixed(3)}</td>
        <td>${r.precision.toFixed(3)}</td><td>${r.f1.toFixed(3)}</td>
        <td>${r.accuracy.toFixed(3)}</td>`;
      tbody.appendChild(tr);
    });
    $("#benchmark-caption").textContent =
      `${data.n_rows.toLocaleString()} transactions · ${data.n_features} features · ` +
      `fraud rate ${(data.fraud_rate * 100).toFixed(2)}% · ranked by ROC-AUC` +
      (data.served_model ? ` · served: ${data.served_model}` : "") + ".";
  } catch (e) {
    $("#benchmark-caption").textContent = "Benchmark unavailable — " + e.message;
  }
}

async function loadShap() {
  try {
    const data = await getJSON("/api/shap-global");
    const box = $("#shap-chart");
    box.innerHTML = "";
    const feats = data.top_features.slice(0, 12);
    const max = Math.max(...feats.map((f) => f.importance), 1e-9);
    feats.forEach((f) => {
      const row = document.createElement("div");
      row.className = "shap-row";
      row.innerHTML = `
        <span class="shap-name">${f.feature}</span>
        <span class="shap-track"><i style="width:${(f.importance / max) * 100}%"></i></span>
        <span class="shap-val">${f.importance.toFixed(3)}</span>`;
      box.appendChild(row);
    });
  } catch (e) {
    $("#shap-chart").textContent = "SHAP report unavailable — " + e.message;
  }
}

$("#score-form").addEventListener("submit", score);
buildForm();
loadBenchmark();
loadShap();
