const state = {
  file: null,
  sampleName: null,
  chart: null,
};

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const fileStatus = document.getElementById("file-status");
const errorBanner = document.getElementById("error-banner");
const form = document.getElementById("forecast-form");
const tsSelect = document.getElementById("timestamp-col");
const energySelect = document.getElementById("energy-col");
const unitSelect = document.getElementById("unit-select");
const applianceSelect = document.getElementById("appliance-select");
const resultsSection = document.getElementById("results-section");

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function populateColumns(info, labelText) {
  clearError();
  tsSelect.innerHTML = "";
  energySelect.innerHTML = "";
  info.columns.forEach((col) => {
    const o1 = new Option(col, col, false, col === info.detected_timestamp_col);
    const o2 = new Option(col, col, false, col === info.detected_energy_col);
    tsSelect.add(o1);
    energySelect.add(o2);
  });
  unitSelect.value = info.detected_unit_hint || "wh_per_interval";
  fileStatus.textContent = `${labelText} · ${info.row_count.toLocaleString()} rows · ${
    info.is_uci_schema ? "UCI 29-col schema detected (Full model)" : "Custom schema detected (Lite model)"
  }`;
  form.classList.remove("hidden");
}

async function inspectUploadedFile(file) {
  state.file = file;
  state.sampleName = null;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/inspect", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to inspect CSV.");
    populateColumns(data, `Loaded: ${file.name}`);
  } catch (err) {
    showError(err.message);
  }
}

async function loadSample(sampleName) {
  state.file = null;
  state.sampleName = sampleName;
  applianceSelect.value = sampleName === "synthetic" ? "ac" : "other";
  try {
    const res = await fetch(`/api/sample/${sampleName}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load sample.");
    const label = sampleName === "uci" ? "Sample: uci_sample.csv" : "Sample: forcasting_ac_fridge.csv";
    populateColumns(data, label);
    await runForecast();
  } catch (err) {
    showError(err.message);
  }
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) inspectUploadedFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) inspectUploadedFile(fileInput.files[0]);
});

document.getElementById("btn-sample-uci").addEventListener("click", () => loadSample("uci"));
document.getElementById("btn-sample-synth").addEventListener("click", () => loadSample("synthetic"));

async function runForecast() {
  clearError();
  const btn = document.getElementById("btn-run");
  btn.disabled = true;
  btn.textContent = "Forecasting...";

  const fd = new FormData(form);
  if (state.file) {
    fd.append("file", state.file);
  } else if (state.sampleName) {
    fd.append("sample_name", state.sampleName);
  }

  try {
    const res = await fetch("/api/forecast", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Forecast failed.");
    renderResults(data);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 24-Hour Forecast";
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runForecast();
});

function renderResults(data) {
  resultsSection.classList.remove("hidden");
  const mi = data.model_info;
  document.getElementById("model-banner").innerHTML =
    `<strong>Model Used:</strong> ${mi.variant.toUpperCase()} (${mi.selected_model}) &nbsp;|&nbsp; ` +
    `<strong>Detected Interval:</strong> ${mi.native_interval_minutes} min → resampled to 10 min (${mi.days_uploaded} days, ${mi.resampled_points} pts)<br>` +
    `<span>${mi.reason}</span>`;

  const k = data.kpis;
  document.getElementById("kpi-1h").textContent = `${k.next_1h_wh.toFixed(0)} Wh`;
  document.getElementById("kpi-1h-sub").textContent = `${k.next_1h_kwh.toFixed(3)} kWh`;
  document.getElementById("kpi-24h").textContent = `${k.next_24h_kwh.toFixed(2)} kWh`;
  document.getElementById("kpi-cost").textContent = `Rs ${k.est_24h_cost_rs.toFixed(2)}`;
  document.getElementById("kpi-peak").textContent = k.peak_time.slice(11);
  document.getElementById("kpi-peak-sub").textContent = `${k.peak_wh_10m.toFixed(1)} Wh/10m (${k.peak_time.slice(0, 10)})`;
  document.getElementById("kpi-standby").textContent = `${k.standby_watts.toFixed(0)} W`;
  document.getElementById("kpi-standby-sub").textContent = `${k.standby_wh_10m.toFixed(1)} Wh/10m (10th pct)`;

  renderChart(data.chart);

  const tm = data.trust_metrics;
  const skill10 = (tm.test_10m_skill * 100).toFixed(1);
  const skill1h = (tm.test_1h_skill * 100).toFixed(1);
  const skill24h = (tm.test_24h_skill * 100).toFixed(1);
  document.getElementById("trust-box").innerHTML = `
    <p><strong>Pre-trained UCI Test Accuracy (${mi.variant.toUpperCase()}):</strong></p>
    <ul>
      <li><strong>Next 10 min:</strong> MAE = ${tm.test_10m_mae_wh} Wh (vs persistence ${tm.persistence_10m_mae_wh} Wh → <strong>${skill10}% skill</strong>)</li>
      <li><strong>Next 1 hour (recursive):</strong> MAE = ${tm.test_1h_mae_wh} Wh (<strong>${skill1h}% skill</strong> vs persistence)</li>
      <li><strong>Next 24 hours (recursive, lower confidence):</strong> MAE = ${tm.test_24h_mae_wh} Wh (<strong>${skill24h}% skill</strong> vs persistence)</li>
    </ul>
    <p class="muted-note">Appliance spikes from human activity are inherently noisy; use the shaded 80% range for planning.</p>
  `;

  const btBox = document.getElementById("backtest-box");
  if (data.personalized_backtest) {
    const bt = data.personalized_backtest;
    const btSkill = (bt.skill_vs_persistence * 100).toFixed(1);
    btBox.classList.remove("hidden");
    btBox.innerHTML = `
      <p><strong>Personalized Backtest on YOUR Appliance (${bt.days_available} days uploaded):</strong></p>
      <p>Trained a quick Lite model on your first 80% (${bt.train_points} pts) and tested on the last 20% (${bt.holdout_points} pts):</p>
      <ul>
        <li>Your Appliance MAE: <strong>${bt.model_mae_wh} Wh</strong> (RMSE ${bt.model_rmse_wh} Wh)</li>
        <li>Persistence Baseline MAE: <strong>${bt.persistence_mae_wh} Wh</strong> → <strong>${btSkill}% skill</strong></li>
      </ul>
    `;
  } else {
    btBox.classList.add("hidden");
  }

  const recsList = document.getElementById("recs-list");
  recsList.innerHTML = "";
  data.recommendations.forEach((r) => {
    const el = document.createElement("div");
    el.className = "rec-item";
    el.innerHTML = `
      <div class="rec-top">
        <span class="rec-cat">${r.category}</span>
        <span class="rec-save">Est. saving: ~${r.estimated_kwh_month} kWh/mo · ~Rs ${r.estimated_rs_month}/mo</span>
      </div>
      <div class="rec-title">${r.title}</div>
      <p class="rec-detail">${r.detail}</p>
    `;
    recsList.appendChild(el);
  });
}

function renderChart(c) {
  const ctx = document.getElementById("forecast-chart").getContext("2d");
  if (state.chart) state.chart.destroy();

  const labels = [...c.history_timestamps, ...c.forecast_timestamps];
  const nHist = c.history_values.length;
  const nFc = c.forecast_values.length;

  const histSeries = [...c.history_values, ...Array(nFc).fill(null)];
  const fcSeries = [...Array(nHist - 1).fill(null), c.history_values[nHist - 1], ...c.forecast_values];
  const q10Series = [...Array(nHist).fill(null), ...c.forecast_q10];
  const q90Series = [...Array(nHist).fill(null), ...c.forecast_q90];

  state.chart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "80% Upper (q90)",
          data: q90Series,
          borderColor: "transparent",
          backgroundColor: "rgba(59, 130, 246, 0.18)",
          pointRadius: 0,
          fill: "+1",
        },
        {
          label: "80% Lower (q10)",
          data: q10Series,
          borderColor: "transparent",
          backgroundColor: "rgba(59, 130, 246, 0.18)",
          pointRadius: 0,
          fill: false,
        },
        {
          label: "Recent History (Wh / 10m)",
          data: histSeries,
          borderColor: "#1e293b",
          borderWidth: 2,
          pointRadius: 0,
        },
        {
          label: "24h Forecast (Wh / 10m)",
          data: fcSeries,
          borderColor: "#2563eb",
          borderWidth: 2.2,
          borderDash: [6, 4],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { ticks: { maxTicksLimit: 10 } },
        y: { beginAtZero: true, title: { display: true, text: "Energy (Wh per 10 min)" } },
      },
      plugins: {
        legend: {
          labels: {
            filter: (item) => !item.text.includes("Upper") && !item.text.includes("Lower"),
          },
        },
      },
    },
  });
}
