import "./style.css";
import { count, money, percent, roiText, signedMoney, tone } from "./format";
import { explain, applyInternet, cloneFeatures, hydrateCustomers, sameFeatures } from "./model";
import { breakEven, expectedValue, policyFromMask, profitCurve, thresholdMask, topDecileMask, type CurvePoint } from "./pnl";
import { nearestThreshold, renderCalibration, renderDeciles, renderDrivers, renderProfitChart } from "./charts";
import type { Customer, Features, Payload, ScoreKey } from "./types";

type Tab = "pnl" | "model" | "inspector";

type State = {
  tab: Tab;
  V: number;
  C: number;
  r: number;
  threshold: number;
  customerId: string;
  draft: Features;
  query: string;
  curve: ScoreKey;
  decile: ScoreKey;
};

const SCORE_ORDER: ScoreKey[] = ["logisticRaw", "logisticCal", "gbdtRaw", "gbdtCal"];

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("Missing #app");

const payload = await loadPayload().catch((error: unknown) => {
  app.innerHTML = '<p class="loading">The simulator data did not load. Serve this folder so data/simulator-data.json is available.</p>';
  console.error(error);
  throw error;
});
const customers = hydrateCustomers(payload);
verify(payload, customers);
const starter = [...customers].sort(
  (a, b) => Math.abs(a.p - 0.45) - Math.abs(b.p - 0.45) || a.id.localeCompare(b.id),
)[0];

const state: State = {
  tab: "pnl",
  V: payload.assumptions.V,
  C: payload.assumptions.C,
  r: payload.assumptions.r,
  threshold: breakEven(payload.assumptions.C, payload.assumptions.r, payload.assumptions.V),
  customerId: starter.id,
  draft: cloneFeatures(starter.features),
  query: "",
  curve: payload.meta.primaryScore,
  decile: payload.meta.primaryScore,
};

let curvePoints: CurvePoint[] = [];
let scrollCustomer = true;

app.innerHTML = shell(payload);
bind();
update();

function shell(data: Payload): string {
  const summary = data.summary;
  return `
    <header class="mast">
      <p class="eyebrow">Retention decisions</p>
      <h1>Churn &amp; Save-Offer ROI Simulator</h1>
      <p class="deck">Most churn models stop at a leaderboard score. This one connects a calibrated probability to the profit of a save offer.</p>
      <p class="byline"><a href="https://vishalmehta.me">Vishal Mehta</a>, analytics and machine learning.</p>
      <ul class="chips">
        <li>${count(summary.rows)} customers</li>
        <li>${percent(summary.churnRate, 1)} churn</li>
        <li>Test set ${count(summary.test)}</li>
        <li>Seed ${data.meta.seed}</li>
      </ul>
    </header>
    <div class="tabs" role="tablist">
      <button id="tab-pnl" role="tab" aria-selected="true" aria-controls="panel-pnl">P&amp;L &amp; Cutoff</button>
      <button id="tab-model" role="tab" aria-selected="false" aria-controls="panel-model">Model Reality Check</button>
      <button id="tab-inspector" role="tab" aria-selected="false" aria-controls="panel-inspector">Single-Customer What-If</button>
    </div>
    <section id="panel-pnl" role="tabpanel">
      <div class="layout">
        <aside class="card">
          <p id="assumption-tag" class="tag">Illustrative defaults</p>
          <h2>Offer economics</h2>
          <p class="fine">Set what a saved customer is worth, what the offer costs, and how often it works.</p>
          ${slider("V", "Customer annual margin (V)", 50, 3000, 10)}
          ${slider("C", "Retention offer cost (C)", 0, 400, 1)}
          ${slider("r", "Expected save rate (r)", 0, 100, 1)}
          <div class="formula">
            <p class="tag">Break-even cutoff</p>
            <p>p* = C / (r × V)</p>
            <p><strong id="pstar-value">0.3333</strong></p>
            <p id="pstar-sentence" class="fine"></p>
          </div>
          ${slider("p", "Score threshold (p)", 0, 100, 0.1)}
          <button id="jump" class="jump" type="button">Jump to profit-optimal cutoff</button>
        </aside>
        <div class="stack">
          <div class="kpis">
            <article class="card kpi"><span>Net profit lift</span><b id="kpi-profit">$0</b><span>versus doing nothing</span></article>
            <article class="card kpi"><span>Customers targeted</span><b id="kpi-targeted">0</b><span id="kpi-share">of the test set</span></article>
            <article class="card kpi"><span>Expected saves</span><b id="kpi-saves">0</b><span>churners kept, in expectation</span></article>
            <article class="card kpi"><span>Expected ROI</span><b id="kpi-roi">n/a</b><span>profit divided by offer spend</span></article>
          </div>
          <article class="card">
            <h3>Other policies</h3>
            <div id="kpi-compare" class="compare"></div>
          </article>
          <article class="card">
            <h2>Expected net profit by cutoff</h2>
            <p id="narrative"></p>
            <svg id="profit-chart" class="chart" role="img"></svg>
            <ul class="legend">
              <li><i class="swatch"></i>Expected profit</li>
              <li><i class="swatch hot"></i>Your cutoff</li>
              <li><i class="swatch dash"></i>Profit-optimal cutoff</li>
            </ul>
            <p id="profit-hover" class="caption">Drag across the chart to read a cutoff.</p>
            <p id="curve-note" class="caption"></p>
          </article>
          <article class="card scroll">
            <h3>Policy comparison</h3>
            <table>
              <thead>
                <tr><th>Policy</th><th>Targeted</th><th>Expected profit</th><th>Holdout backtest</th><th>Expected saves</th><th>ROI</th></tr>
              </thead>
              <tbody id="policy-body"></tbody>
            </table>
            <p class="caption">Expected profit sums p × r × V - C over targeted customers. The holdout backtest replaces p with the actual churn label.</p>
          </article>
        </div>
      </div>
    </section>
    <section id="panel-model" role="tabpanel" hidden>
      <div class="stack">
        <article class="card">
          <h2>Did the score earn its cutoff?</h2>
          <p id="economics-reminder" class="reminder"></p>
          <div class="scroll">
            <table>
              <thead>
                <tr><th>Model</th><th>Calibration</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>Log loss</th><th>Test net profit</th></tr>
              </thead>
              <tbody id="model-body"></tbody>
            </table>
          </div>
          <p id="selection-note" class="caption"></p>
          <p class="caption">Test net profit is a holdout backtest at p* = C / (r × V). A targeted customer who churned contributes r × V - C. A targeted customer who stayed costs C. The P&amp;L chart instead uses expected value from the probabilities.</p>
        </article>
        <div class="layout">
          <article class="card">
            <h3>Calibration</h3>
            <div id="curve-toggles" class="toggles"></div>
            <svg id="calibration-chart" class="chart" role="img"></svg>
            <p id="calibration-summary" class="caption"></p>
          </article>
          <article class="card">
            <h3>Decile lift</h3>
            <div id="decile-toggles" class="toggles"></div>
            <svg id="decile-chart" class="chart" role="img"></svg>
            <p class="caption">Decile 1 is the highest predicted risk. The dashed line is the test churn rate.</p>
          </article>
        </div>
        <article class="card scroll">
          <table>
            <thead><tr><th>Decile</th><th>Customers</th><th>Predicted</th><th>Actual churn</th><th>Lift</th></tr></thead>
            <tbody id="decile-body"></tbody>
          </table>
        </article>
        <article class="card">
          <h3>Top churn drivers</h3>
          <p class="fine">Mean absolute contribution in the logistic model. The sentences are associations, not causes.</p>
          <svg id="driver-chart" class="chart" role="img"></svg>
          <div id="driver-list" class="drivers"></div>
          <p id="driver-note" class="caption"></p>
        </article>
        <article class="card note">
          <h3>Honest methodology</h3>
          <p>A churn model estimates who is likely to leave if you do nothing. It does not estimate who will stay because you made an offer. The save rate is an assumption. In a real deployment, measure it with a randomized holdout: send the offer to a random part of the targeted group, hold the rest out, and estimate the save rate from the difference. Until that test exists, read the profit figures as decision math under your assumptions, not as cash you will book.</p>
          <p>The split is stratified 60/20/20 with seed ${data.meta.seed}. Preprocessing is fit on the training split only. Calibration is fit on the validation split, and the choice between sigmoid and isotonic uses validation Brier score. Early stopping for the gradient boosting model also uses that validation split, so its validation score is a little optimistic. Reported metrics use the test split only.</p>
          <p id="data-note"></p>
          <p>${escapeHtml(data.meta.droppedFeatureReason)} ${escapeHtml(data.assumptions.note)}</p>
        </article>
      </div>
    </section>
    <section id="panel-inspector" role="tabpanel" hidden>
      <div class="layout">
        <aside class="card">
          <h2>Holdout customer</h2>
          <input id="search" class="search" type="search" placeholder="Search id, contract, internet" aria-label="Search customers" />
          <div class="quick">
            <button type="button" data-pick="high">Highest risk</button>
            <button type="button" data-pick="near">Near the cutoff</button>
            <button type="button" data-pick="low">Lowest risk</button>
            <button type="button" data-pick="random">Random</button>
          </div>
          <p id="match-count" class="fine"></p>
          <div id="people" class="people"></div>
          <h3>Levers</h3>
          <label class="slider"><span>Tenure (months)</span><output id="out-tenure"></output><input id="lever-tenure" type="range" min="0" max="72" step="1" /></label>
          <label class="slider"><span>Monthly charges</span><output id="out-monthly"></output><input id="lever-monthly" type="range" min="18" max="120" step="1" /></label>
          <label>Contract <select id="lever-contract" class="field"></select></label>
          <label>Internet service <select id="lever-internet" class="field"></select></label>
          <div id="tech-field"><label>Tech support <select id="lever-tech" class="field"></select></label><p id="tech-locked" class="fine" hidden>No internet service</p></div>
          <label>Payment method <select id="lever-payment" class="field"></select></label>
          <label>Paperless billing <select id="lever-paper" class="field"></select></label>
          <p><button id="reset" class="text-btn" type="button">Reset levers</button></p>
        </aside>
        <div class="stack">
          <article class="card">
            <p class="tag" id="inspector-model"></p>
            <p id="customer-title" class="fine"></p>
            <p id="live-p" class="prob">0%</p>
            <div class="meter" aria-hidden="true"><span id="prob-bar"></span></div>
            <p id="badge" class="badge hold">Do Not Target</p>
            <p id="ev-line" class="math"></p>
            <p id="outcome" class="fine"></p>
            <div class="formula">
              <p class="tag">Economics on this offer</p>
              ${slider("V", "Margin (V)", 50, 3000, 10)}
              ${slider("C", "Offer cost (C)", 0, 400, 1)}
              ${slider("r", "Save rate (r)", 0, 100, 1)}
              <p id="inspector-pstar" class="fine"></p>
            </div>
          </article>
          <article class="card">
            <h3>What pushes the score</h3>
            <div class="reasons">
              <div>
                <p class="tag">Pushes risk up</p>
                <ul id="reason-up" class="reason-col"></ul>
              </div>
              <div>
                <p class="tag">Pushes risk down</p>
                <ul id="reason-down" class="reason-col"></ul>
              </div>
            </div>
            <p id="reason-note" class="caption"></p>
          </article>
        </div>
      </div>
    </section>
    <footer class="cta">
      <p>Want to see how this works on your own data? <a href="https://vishalmehta.me">Book a free 20-minute call to compare notes.</a></p>
    </footer>
  `;
}

function slider(key: string, label: string, min: number, max: number, step: number): string {
  return `<label class="slider"><span>${label}</span><output data-out="${key}"></output><input class="econ" data-key="${key}" type="range" min="${min}" max="${max}" step="${step}" /></label>`;
}

function bind(): void {
  document.querySelectorAll<HTMLButtonElement>("[role='tab']").forEach((button) => {
    button.addEventListener("click", () => {
      const tab = button.id.replace("tab-", "") as Tab;
      state.tab = tab;
      scrollCustomer = tab === "inspector";
      update();
    });
  });
  document.querySelectorAll<HTMLInputElement>(".econ").forEach((input) => {
    input.addEventListener("input", () => {
      const key = input.dataset.key;
      const value = Number(input.value);
      if (key === "V") state.V = value;
      if (key === "C") state.C = value;
      if (key === "r") state.r = value / 100;
      if (key === "p") state.threshold = value / 100;
      update();
    });
  });
  byId("jump").addEventListener("click", () => {
    state.threshold = breakEven(state.C, state.r, state.V);
    update();
  });
  byId("search").addEventListener("input", (event) => {
    state.query = (event.target as HTMLInputElement).value;
    renderPeople();
  });
  document.querySelectorAll<HTMLButtonElement>("[data-pick]").forEach((button) => {
    button.addEventListener("click", () => pick(button.dataset.pick ?? "random"));
  });
  byId("reset").addEventListener("click", () => {
    state.draft = cloneFeatures(currentCustomer().features);
    update();
  });
  bindSelect("lever-contract", "Contract");
  byId("lever-internet").addEventListener("change", (event) => {
    state.draft = applyInternet(state.draft, (event.target as HTMLSelectElement).value);
    update();
  });
  bindSelect("lever-tech", "TechSupport");
  bindSelect("lever-payment", "PaymentMethod");
  bindSelect("lever-paper", "PaperlessBilling");
  byId("lever-tenure").addEventListener("input", (event) => {
    state.draft = { ...state.draft, tenure: Number((event.target as HTMLInputElement).value) };
    update();
  });
  byId("lever-monthly").addEventListener("input", (event) => {
    state.draft = { ...state.draft, MonthlyCharges: Number((event.target as HTMLInputElement).value) };
    update();
  });
  const chart = byId<SVGSVGElement>("profit-chart");
  chart.addEventListener("mousemove", (event) => {
    const rect = chart.getBoundingClientRect();
    const fraction = (event.clientX - rect.left) / rect.width;
    const x = fraction * 720;
    const plot = (x - 64) / (720 - 64 - 18);
    const point = nearestThreshold(curvePoints, Math.min(1, Math.max(0, plot)));
    byId("profit-hover").textContent = `At a ${percent(point.threshold, 1)} cutoff, expected profit is ${signedMoney(point.profit)} across ${count(point.targeted)} customers.`;
  });
  fillSelect(byId("lever-contract"), ["Month-to-month", "One year", "Two year"]);
  fillSelect(byId("lever-internet"), ["DSL", "Fiber optic", "No"]);
  fillSelect(byId("lever-tech"), ["Yes", "No"]);
  fillSelect(byId("lever-payment"), [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
  ]);
  fillSelect(byId("lever-paper"), ["Yes", "No"]);
  renderToggles("curve-toggles", () => state.curve, (key) => {
    state.curve = key;
    update();
  });
  renderToggles("decile-toggles", () => state.decile, (key) => {
    state.decile = key;
    update();
  });
}

function update(): void {
  const pStar = breakEven(state.C, state.r, state.V);
  const rows = scored(payload.meta.primaryScore);
  const yours = policyFromMask(rows, thresholdMask(rows, state.threshold), state.r, state.V, state.C);
  const optimal = policyFromMask(rows, thresholdMask(rows, pStar), state.r, state.V, state.C);
  const everyone = policyFromMask(rows, rows.map(() => true), state.r, state.V, state.C);
  const decile = policyFromMask(rows, topDecileMask(rows, payload.summary.topDecileCount), state.r, state.V, state.C);
  const nothing = policyFromMask(rows, rows.map(() => false), state.r, state.V, state.C);
  setTabs();
  syncEconomics(pStar);
  paintKpis(yours, { nothing, everyone, decile, optimal });
  paintChart(rows, pStar, yours.expectedProfit);
  paintPolicies([
    ["Do nothing", nothing, false],
    ["Target everyone", everyone, false],
    ["Top decile", decile, false],
    ["Profit-optimal cutoff", optimal, false],
    ["Your cutoff", yours, true],
  ]);
  paintModel(pStar);
  paintDrivers();
  paintInspector();
  renderPeople();
}

function setTabs(): void {
  (["pnl", "model", "inspector"] as Tab[]).forEach((tab) => {
    const selected = state.tab === tab;
    const button = byId(`tab-${tab}`);
    button.setAttribute("aria-selected", String(selected));
    byId(`panel-${tab}`).hidden = !selected;
  });
}

function syncEconomics(pStar: number): void {
  const defaults =
    state.V === payload.assumptions.V && state.C === payload.assumptions.C && state.r === payload.assumptions.r;
  byId("assumption-tag").textContent = defaults ? "Illustrative defaults" : "Custom assumptions";
  const shown: Record<string, string> = {
    V: money(state.V),
    C: money(state.C),
    r: percent(state.r, 0),
    p: !Number.isFinite(state.threshold) || state.threshold > 1 ? "Above 100%" : percent(state.threshold, 1),
  };
  document.querySelectorAll<HTMLOutputElement>("[data-out]").forEach((output) => {
    output.textContent = shown[output.dataset.out ?? ""] ?? "";
  });
  document.querySelectorAll<HTMLInputElement>(".econ").forEach((input) => {
    if (document.activeElement === input) return;
    const key = input.dataset.key;
    if (key === "V") input.value = String(state.V);
    if (key === "C") input.value = String(state.C);
    if (key === "r") input.value = String(state.r * 100);
    if (key === "p") input.value = String(sliderPercent(state.threshold));
  });
  byId("pstar-value").textContent = thresholdText(pStar);
  byId("pstar-sentence").textContent = pStarSentence(pStar);
  byId("inspector-pstar").textContent = `Break-even cutoff p* = ${thresholdText(pStar)}. Send the offer when the live probability clears it.`;
}

function paintKpis(
  yours: ReturnType<typeof policyFromMask>,
  others: Record<string, ReturnType<typeof policyFromMask>>,
): void {
  paintMoney("kpi-profit", yours.expectedProfit);
  byId("kpi-targeted").textContent = count(yours.targeted);
  byId("kpi-share").textContent = `${percent(yours.targetedShare, 1)} of ${count(payload.summary.test)} test customers`;
  byId("kpi-saves").textContent = yours.expectedSaves.toFixed(1);
  const roi = byId("kpi-roi");
  roi.textContent = roiText(yours.roi);
  roi.className = yours.roi === null ? "" : tone(yours.roi);
  const compare = byId("kpi-compare");
  compare.replaceChildren();
  for (const [label, stats] of [
    ["Do nothing", others.nothing],
    ["Target everyone", others.everyone],
    ["Top decile", others.decile],
  ] as const) {
    const row = document.createElement("div");
    const name = document.createElement("span");
    name.textContent = label;
    const value = document.createElement("strong");
    value.textContent = signedMoney(stats.expectedProfit);
    value.className = tone(stats.expectedProfit);
    row.append(name, value);
    compare.append(row);
  }
  const every = others.everyone.expectedProfit;
  const best = others.optimal.expectedProfit;
  const pStar = breakEven(state.C, state.r, state.V);
  if (!Number.isFinite(pStar) || pStar > 1) {
    byId("narrative").textContent = "No cutoff pays for itself under these assumptions. Doing nothing is the profit-optimal policy.";
  } else {
    const everyText = every < 0
      ? `Targeting everyone loses ${money(Math.abs(every))} in expected value.`
      : `Targeting everyone makes ${money(every)} in expected value.`;
    const bestText = best > 0
      ? ` The profit-optimal cutoff makes ${money(best)}.`
      : ` The profit-optimal cutoff lands at ${signedMoney(best)}.`;
    byId("narrative").textContent = everyText + bestText;
  }
}

function paintChart(rows: ReturnType<typeof scored>, pStar: number, selectedProfit: number): void {
  curvePoints = profitCurve(rows, state.r, state.V, state.C);
  renderProfitChart(byId<SVGSVGElement>("profit-chart"), curvePoints, state.threshold, selectedProfit, pStar);
  const model = payload.models[payload.meta.primaryModel];
  byId("curve-note").textContent = `The curve uses calibrated ${model.label} scores on the ${count(payload.summary.test)} test customers. Your economics are illustrative assumptions.`;
}

function paintPolicies(rows: [string, ReturnType<typeof policyFromMask>, boolean][]): void {
  const body = byId("policy-body");
  body.replaceChildren();
  for (const [label, stats, active] of rows) {
    const tr = document.createElement("tr");
    if (active) tr.className = "active";
    tr.append(
      cell(label),
      cell(`${count(stats.targeted)} (${percent(stats.targetedShare, 1)})`),
      moneyCell(stats.expectedProfit),
      moneyCell(stats.realizedProfit),
      cell(stats.expectedSaves.toFixed(1)),
      cell(roiText(stats.roi)),
    );
    body.append(tr);
  }
}

function paintModel(pStar: number): void {
  const modelName = payload.models[payload.meta.primaryModel].label;
  byId("economics-reminder").textContent = `Test net profit uses your current economics on the ${modelName} comparison: margin ${money(state.V)}, offer cost ${money(state.C)}, save rate ${percent(state.r, 0)}, break-even ${thresholdText(pStar)}.`;
  const body = byId("model-body");
  body.replaceChildren();
  for (const key of SCORE_ORDER) {
    const model = key.startsWith("logistic") ? payload.models.logistic : payload.models.gbdt;
    const calibrated = key.endsWith("Cal");
    const metrics = calibrated ? model.calibrated : model.uncalibrated;
    const stats = policyFromMask(scored(key), thresholdMask(scored(key), pStar), state.r, state.V, state.C);
    const tr = document.createElement("tr");
    if (key === payload.meta.primaryScore) tr.className = "active";
    tr.append(
      cell(model.label + (key === payload.meta.primaryScore ? " (simulator)" : "")),
      cell(calibrated ? model.calibrationMethod : "Uncalibrated"),
      cell(metrics.rocAuc.toFixed(3)),
      cell(metrics.prAuc.toFixed(3)),
      cell(metrics.brier.toFixed(3)),
      cell(metrics.logLoss.toFixed(3)),
      moneyCell(stats.realizedProfit),
    );
    body.append(tr);
  }
  byId("selection-note").textContent = [payload.models.logistic, payload.models.gbdt].map(selectionSentence).join(" ");
  const bins = payload.calibrationCurves[state.curve];
  renderCalibration(byId<SVGSVGElement>("calibration-chart"), bins);
  byId("calibration-summary").textContent = calibrationSummary(bins);
  const deciles = payload.deciles[state.decile];
  renderDeciles(byId<SVGSVGElement>("decile-chart"), deciles, payload.summary.testChurnRate);
  const decileBody = byId("decile-body");
  decileBody.replaceChildren();
  for (const row of deciles) {
    const tr = document.createElement("tr");
    tr.append(
      cell(String(row.decile)),
      cell(count(row.count)),
      cell(percent(row.meanPred, 1)),
      cell(percent(row.obsRate, 1)),
      cell(row.lift.toFixed(2) + "x"),
    );
    decileBody.append(tr);
  }
  markToggles("curve-toggles", state.curve);
  markToggles("decile-toggles", state.decile);
  const summary = payload.summary;
  byId("data-note").textContent = `${payload.meta.datasetName}, ${count(summary.rows)} customers, ${count(summary.churners)} churners. Train ${count(summary.train)}, validation ${count(summary.validation)}, test ${count(summary.test)}. ${summary.blankTotalChargesFilled} blank TotalCharges values are filled with 0. Source: ${payload.meta.datasetMirror} (${payload.meta.datasetLicense}).`;
}

function paintDrivers(): void {
  renderDrivers(byId<SVGSVGElement>("driver-chart"), payload.drivers);
  const list = byId("driver-list");
  list.replaceChildren();
  for (const driver of payload.drivers.slice(0, 6)) {
    const p = document.createElement("p");
    const strong = document.createElement("strong");
    strong.textContent = driver.label + ". ";
    p.append(strong, document.createTextNode(driver.detail));
    list.append(p);
  }
  byId("driver-note").textContent = payload.driverNote;
}

function paintInspector(): void {
  const customer = currentCustomer();
  const edited = !sameFeatures(state.draft, customer.features);
  const live = explain(payload.inspectorModel, state.draft);
  const offer = shouldOffer(live.probability, state.C, state.r, state.V);
  byId("inspector-model").textContent = payload.inspectorModel.label;
  byId("customer-title").textContent = `${customer.id} · original ${customer.features.Contract.toLowerCase()} · ${customer.features.tenure} months`;
  byId("live-p").textContent = percent(live.probability, 1);
  byId<HTMLElement>("prob-bar").style.width = percent(live.probability, 1);
  const badge = byId("badge");
  badge.textContent = offer ? "Send Save Offer" : "Do Not Target";
  badge.className = offer ? "badge send" : "badge hold";
  const ev = expectedValue(live.probability, state.r, state.V, state.C);
  byId("ev-line").textContent = `Expected value = ${live.probability.toFixed(3)} × ${state.r.toFixed(2)} × ${money(state.V)} - ${money(state.C)} = ${signedMoney(ev, 2)}.`;
  const primary = payload.models[payload.meta.primaryModel].label;
  const original = `Original ${primary} holdout score: ${percent(customer.primaryP, 1)}. Actual outcome: ${customer.y === 1 ? "churned" : "stayed"}.`;
  byId("outcome").textContent = edited ? `Levers differ from the holdout customer. ${original}` : original;
  fillReasons("reason-up", live.up);
  fillReasons("reason-down", live.down);
  const method = payload.inspectorModel.calibration.method;
  byId("reason-note").textContent = method === "isotonic"
    ? "Reason codes explain the logistic score. Isotonic calibration then maps that score in steps, so a small lever move can stay on the same probability until it crosses a step."
    : "Reason codes explain the logistic score. Sigmoid calibration is a smooth map of that score.";
  setIfIdle("lever-tenure", String(state.draft.tenure));
  setIfIdle("lever-monthly", String(state.draft.MonthlyCharges));
  byId<HTMLOutputElement>("out-tenure").textContent = String(state.draft.tenure);
  byId<HTMLOutputElement>("out-monthly").textContent = money(state.draft.MonthlyCharges);
  setIfIdle("lever-contract", state.draft.Contract);
  setIfIdle("lever-internet", state.draft.InternetService);
  setIfIdle("lever-payment", state.draft.PaymentMethod);
  setIfIdle("lever-paper", state.draft.PaperlessBilling);
  const locked = state.draft.InternetService === "No";
  byId("lever-tech").hidden = locked;
  byId("tech-locked").hidden = !locked;
  if (!locked) setIfIdle("lever-tech", state.draft.TechSupport);
}

function renderPeople(): void {
  const query = state.query.trim().toLowerCase();
  const matches = customers.filter((customer) => {
    if (!query) return true;
    const blob = `${customer.id} ${customer.features.Contract} ${customer.features.InternetService}`.toLowerCase();
    return blob.includes(query);
  });
  matches.sort((a, b) => b.p - a.p || a.id.localeCompare(b.id));
  const shown = matches.slice(0, 60);
  byId("match-count").textContent = matches.length
    ? `${count(Math.min(shown.length, matches.length))} of ${count(matches.length)} matches`
    : "No matches";
  const list = byId("people");
  list.replaceChildren();
  for (const customer of shown) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(customer.id === state.customerId));
    const title = document.createElement("strong");
    title.textContent = customer.id;
    const meta = document.createElement("small");
    meta.textContent = `${customer.features.Contract} · ${customer.features.tenure} mo · ${percent(customer.p, 0)} · ${customer.y ? "churned" : "stayed"}`;
    button.append(title, meta);
    button.addEventListener("click", () => selectCustomer(customer));
    list.append(button);
    if (scrollCustomer && customer.id === state.customerId) button.scrollIntoView({ block: "nearest" });
  }
  scrollCustomer = false;
}

function selectCustomer(customer: Customer): void {
  state.customerId = customer.id;
  state.draft = cloneFeatures(customer.features);
  scrollCustomer = true;
  update();
}

function pick(kind: string): void {
  const pStar = breakEven(state.C, state.r, state.V);
  let choice = customers[0];
  if (kind === "high") choice = [...customers].sort((a, b) => b.p - a.p)[0];
  else if (kind === "low") choice = [...customers].sort((a, b) => a.p - b.p)[0];
  else if (kind === "near") {
    const target = Number.isFinite(pStar) ? Math.min(1, Math.max(0, pStar)) : 0.5;
    choice = [...customers].sort((a, b) => Math.abs(a.p - target) - Math.abs(b.p - target))[0];
  } else choice = customers[Math.floor(Math.random() * customers.length)];
  selectCustomer(choice);
}

function renderToggles(id: string, current: () => ScoreKey, choose: (key: ScoreKey) => void): void {
  const host = byId(id);
  host.replaceChildren();
  for (const key of SCORE_ORDER) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.score = key;
    button.textContent = scoreLabel(key);
    button.addEventListener("click", () => choose(key));
    host.append(button);
  }
  markToggles(id, current());
}

function markToggles(id: string, key: ScoreKey): void {
  byId(id).querySelectorAll<HTMLButtonElement>("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.score === key));
  });
}

function scored(key: ScoreKey): { p: number; y: number }[] {
  return payload.scores[key].map((p, index) => ({ p, y: payload.scores.y[index] }));
}

function currentCustomer(): Customer {
  return customers.find((customer) => customer.id === state.customerId) ?? customers[0];
}

function shouldOffer(probability: number, cost: number, saveRate: number, margin: number): boolean {
  if (!(saveRate > 0) || !(margin > 0)) return false;
  if (cost <= 0) return true;
  return probability >= cost / (saveRate * margin);
}

function thresholdText(value: number): string {
  if (!Number.isFinite(value) || value > 1) return "Above 100%";
  if (value === 0) return "0%";
  return value.toFixed(4);
}

function sliderPercent(value: number): number {
  if (!Number.isFinite(value)) return 100;
  return Math.min(100, Math.max(0, value * 100));
}

function pStarSentence(pStar: number): string {
  if (!Number.isFinite(pStar)) return "A save rate of zero means the offer never pays. The profit-optimal choice is to send nothing.";
  if (pStar > 1) return "Under these assumptions the offer costs more than a certain save can return. The profit-optimal choice is to send nothing.";
  return `At a ${percent(state.r, 0)} save rate, a ${money(state.C)} offer, and ${money(state.V)} of margin, the offer pays for itself when churn risk is at least ${percent(pStar, 1)}.`;
}

function selectionSentence(model: Payload["models"]["logistic"]): string {
  const raw = model.uncalibrated.brier;
  const calibrated = model.calibrated.brier;
  const chosen = `${model.label} validation Brier is ${model.validationBrier.sigmoid.toFixed(3)} for sigmoid and ${model.validationBrier.isotonic.toFixed(3)} for isotonic, so ${model.calibrationMethod} is used.`;
  if (calibrated > raw + 0.002) {
    return `${chosen} On the test set, Brier moves from ${raw.toFixed(3)} to ${calibrated.toFixed(3)}, so the map does not improve there.`;
  }
  if (calibrated < raw - 0.002) {
    return `${chosen} On the test set, Brier improves from ${raw.toFixed(3)} to ${calibrated.toFixed(3)}.`;
  }
  return `${chosen} On the test set, Brier stays near ${calibrated.toFixed(3)}.`;
}

function calibrationSummary(bins: Payload["calibrationCurves"]["logisticCal"]): string {
  let gap = 0;
  let total = 0;
  for (const bin of bins) {
    if (!bin.count || bin.meanPred === null || bin.obsRate === null) continue;
    gap += bin.count * Math.abs(bin.meanPred - bin.obsRate);
    total += bin.count;
  }
  const average = total ? gap / total : 0;
  return `Weighted gap between predicted and actual churn: ${percent(average, 1)}. Circle size is the number of test customers in the bin. The dashed line is perfect calibration.`;
}

function scoreLabel(key: ScoreKey): string {
  const model = key.startsWith("logistic") ? payload.models.logistic : payload.models.gbdt;
  return `${model.label}, ${key.endsWith("Cal") ? model.calibrationMethod : "uncalibrated"}`;
}

function paintMoney(id: string, value: number): void {
  const element = byId(id);
  element.textContent = signedMoney(value);
  element.className = tone(value);
}

function moneyCell(value: number): HTMLTableCellElement {
  const td = cell(signedMoney(value));
  td.className = tone(value);
  return td;
}

function cell(value: string): HTMLTableCellElement {
  const td = document.createElement("td");
  td.textContent = value;
  return td;
}

function fillReasons(id: string, reasons: string[]): void {
  const list = byId(id);
  list.replaceChildren();
  if (!reasons.length) {
    const item = document.createElement("li");
    item.textContent = "No strong driver in this direction.";
    list.append(item);
    return;
  }
  for (const reason of reasons) {
    const item = document.createElement("li");
    item.textContent = reason;
    list.append(item);
  }
}

function fillSelect(select: HTMLSelectElement, values: string[]): void {
  select.replaceChildren();
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.append(option);
  }
}

function bindSelect(id: string, key: keyof Features): void {
  byId(id).addEventListener("change", (event) => {
    const value = (event.target as HTMLSelectElement).value;
    state.draft = { ...state.draft, [key]: value } as Features;
    update();
  });
}

function setIfIdle(id: string, value: string): void {
  const element = byId<HTMLInputElement | HTMLSelectElement>(id);
  if (document.activeElement === element) return;
  element.value = value;
}

function byId<T extends Element = HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing #${id}`);
  return element as unknown as T;
}

function escapeHtml(value: string): string {
  return value.replace(/[&<>]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[char] ?? char);
}

async function loadPayload(): Promise<Payload> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/simulator-data.json`);
  if (!response.ok) throw new Error(`Simulator data returned ${response.status}`);
  return response.json() as Promise<Payload>;
}

function verify(data: Payload, rows: Customer[]): void {
  const issues: string[] = [];
  const checkRows = data.scores[data.check.score].map((p, index) => ({ p, y: data.scores.y[index] }));
  const pStar = breakEven(data.check.C, data.check.r, data.check.V);
  const compare = (name: string, actual: { targeted: number; expectedProfit: number }, expected: { targeted: number; expectedProfit: number }) => {
    if (actual.targeted !== expected.targeted) issues.push(`${name} targeted ${actual.targeted} vs ${expected.targeted}`);
    if (Math.abs(actual.expectedProfit - expected.expectedProfit) > 1) {
      issues.push(`${name} profit ${actual.expectedProfit.toFixed(2)} vs ${expected.expectedProfit.toFixed(2)}`);
    }
  };
  compare("optimal", policyFromMask(checkRows, thresholdMask(checkRows, pStar), data.check.r, data.check.V, data.check.C), data.check.optimal);
  compare("everyone", policyFromMask(checkRows, checkRows.map(() => true), data.check.r, data.check.V, data.check.C), data.check.everyone);
  compare("decile", policyFromMask(checkRows, topDecileMask(checkRows, data.summary.topDecileCount), data.check.r, data.check.V, data.check.C), data.check.topDecile);
  let reasonMismatches = 0;
  for (const customer of rows) {
    const live = explain(data.inspectorModel, customer.features);
    if (Math.abs(live.probability - customer.p) > 1e-3) issues.push(`probability ${customer.id}`);
    if (live.up.join("|") !== customer.up.join("|") || live.down.join("|") !== customer.down.join("|")) reasonMismatches += 1;
  }
  if (reasonMismatches) issues.push(`${reasonMismatches} reason mismatches`);
  if (issues.length) console.error("Simulator check failed", issues.slice(0, 12));
}
