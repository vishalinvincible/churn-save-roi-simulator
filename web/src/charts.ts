import type { Bin, Decile, Driver } from "./types";
import type { CurvePoint } from "./pnl";
import { money, percent } from "./format";

const SVG_NS = "http://www.w3.org/2000/svg";

function node(name: string, attrs: Record<string, string | number>): SVGElement {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, String(value));
  return element;
}

function text(x: number, y: number, value: string, anchor: "start" | "middle" | "end" = "start"): SVGElement {
  const element = node("text", { x, y, "text-anchor": anchor, class: "chart-label" });
  element.textContent = value;
  return element;
}

export function renderProfitChart(
  host: SVGSVGElement,
  points: CurvePoint[],
  selectedThreshold: number,
  selectedProfit: number,
  optimalThreshold: number,
): void {
  const width = 720;
  const height = 320;
  const pad = { left: 64, right: 18, top: 16, bottom: 36 };
  host.setAttribute("viewBox", `0 0 ${width} ${height}`);
  host.replaceChildren();
  const profits = points.map((point) => point.profit);
  const min = Math.min(0, ...profits, selectedProfit);
  const max = Math.max(0, ...profits, selectedProfit);
  const span = max - min || 1;
  const yMin = min - span * 0.1;
  const yMax = max + span * 0.12;
  const xOf = (threshold: number) => pad.left + Math.min(1, Math.max(0, threshold)) * (width - pad.left - pad.right);
  const yOf = (profit: number) => pad.top + ((yMax - profit) / (yMax - yMin)) * (height - pad.top - pad.bottom);
  for (const value of axisTicks(yMin, yMax)) {
    const y = yOf(value);
    host.append(node("line", { x1: pad.left, x2: width - pad.right, y1: y, y2: y, class: value === 0 ? "zero" : "grid" }));
    host.append(text(pad.left - 8, y + 4, axisMoney(value), "end"));
  }
  if (!axisTicks(yMin, yMax).some((value) => value === 0)) {
    host.append(
      node("line", {
        x1: pad.left,
        x2: width - pad.right,
        y1: yOf(0),
        y2: yOf(0),
        class: "zero",
      }),
    );
  }
  const path = points
    .map((point, index) => `${index === 0 ? "M" : "L"} ${xOf(point.threshold).toFixed(2)} ${yOf(point.profit).toFixed(2)}`)
    .join(" ");
  host.append(node("path", { d: path, class: "series" }));
  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    host.append(text(xOf(fraction), height - 12, percent(fraction, 0), "middle"));
  }
  const optimalX = xOf(Number.isFinite(optimalThreshold) ? optimalThreshold : 1);
  host.append(node("line", { x1: optimalX, x2: optimalX, y1: pad.top, y2: height - pad.bottom, class: "marker-optimal" }));
  const selectedX = xOf(Number.isFinite(selectedThreshold) ? selectedThreshold : 1);
  host.append(node("line", { x1: selectedX, x2: selectedX, y1: pad.top, y2: height - pad.bottom, class: "marker-selected" }));
  host.append(node("circle", { cx: selectedX, cy: yOf(selectedProfit), r: 4.5, class: "marker-dot" }));
  host.setAttribute(
    "aria-label",
    `Expected net profit across cutoffs. Your cutoff profit is ${money(selectedProfit)}.`,
  );
}

function axisTicks(min: number, max: number): number[] {
  const rough = (max - min) / 4 || 1;
  const power = 10 ** Math.floor(Math.log10(Math.abs(rough)));
  const step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((candidate) => candidate >= rough) ?? rough;
  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let value = start; value <= max + step * 0.01; value += step) ticks.push(Math.round(value));
  if (!ticks.includes(0) && min < 0 && max > 0) ticks.push(0);
  return [...new Set(ticks)].sort((a, b) => a - b);
}

function axisMoney(value: number): string {
  const sign = value < 0 ? "-" : "";
  const absolute = Math.abs(value);
  if (absolute >= 1000) {
    const digits = absolute >= 10000 ? 0 : 1;
    return sign + "$" + (absolute / 1000).toFixed(digits) + "k";
  }
  return sign + "$" + Math.round(absolute).toString();
}

export function renderCalibration(host: SVGSVGElement, bins: Bin[]): void {
  const width = 520;
  const height = 320;
  const pad = { left: 46, right: 16, top: 16, bottom: 40 };
  host.setAttribute("viewBox", `0 0 ${width} ${height}`);
  host.replaceChildren();
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const xOf = (value: number) => pad.left + value * plotW;
  const yOf = (value: number) => pad.top + (1 - value) * plotH;
  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    host.append(node("line", { x1: xOf(fraction), x2: xOf(fraction), y1: pad.top, y2: pad.top + plotH, class: "grid" }));
    host.append(node("line", { x1: pad.left, x2: pad.left + plotW, y1: yOf(fraction), y2: yOf(fraction), class: "grid" }));
    host.append(text(xOf(fraction), height - 14, percent(fraction, 0), "middle"));
    host.append(text(pad.left - 8, yOf(fraction) + 4, percent(fraction, 0), "end"));
  }
  host.append(
    node("line", {
      x1: xOf(0),
      y1: yOf(0),
      x2: xOf(1),
      y2: yOf(1),
      class: "marker-optimal",
    }),
  );
  const filled = bins.filter((bin) => bin.count > 0 && bin.meanPred !== null && bin.obsRate !== null);
  const maxCount = Math.max(1, ...filled.map((bin) => bin.count));
  for (const bin of filled) {
    const radius = 5 + 11 * Math.sqrt(bin.count / maxCount);
    host.append(
      node("circle", {
        cx: xOf(bin.meanPred ?? 0),
        cy: yOf(bin.obsRate ?? 0),
        r: radius.toFixed(2),
        class: "cal-dot",
      }),
    );
  }
  host.append(text(pad.left + plotW / 2, height - 1, "Predicted probability", "middle"));
  host.setAttribute("aria-label", "Calibration plot of predicted probability against actual churn rate.");
}

export function renderDeciles(host: SVGSVGElement, rows: Decile[], baseRate: number): void {
  const width = 520;
  const height = 320;
  const pad = { left: 46, right: 12, top: 16, bottom: 36 };
  host.setAttribute("viewBox", `0 0 ${width} ${height}`);
  host.replaceChildren();
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const maxRate = Math.max(baseRate, ...rows.map((row) => Math.max(row.obsRate, row.meanPred)), 0.2);
  const yMax = Math.min(1, maxRate * 1.15);
  const band = plotW / rows.length;
  const yOf = (value: number) => pad.top + (1 - value / yMax) * plotH;
  for (const fraction of [0, 0.5, 1]) {
    const value = yMax * fraction;
    host.append(node("line", { x1: pad.left, x2: pad.left + plotW, y1: yOf(value), y2: yOf(value), class: "grid" }));
    host.append(text(pad.left - 8, yOf(value) + 4, percent(value, 0), "end"));
  }
  rows.forEach((row, index) => {
    const x = pad.left + index * band + band * 0.18;
    const barW = band * 0.64;
    const y = yOf(row.obsRate);
    host.append(
      node("rect", {
        x,
        y,
        width: barW,
        height: Math.max(0, pad.top + plotH - y),
        class: index === 0 ? "bar bar-hot" : "bar",
      }),
    );
    host.append(text(x + barW / 2, height - 14, String(row.decile), "middle"));
  });
  host.append(
    node("line", {
      x1: pad.left,
      x2: pad.left + plotW,
      y1: yOf(baseRate),
      y2: yOf(baseRate),
      class: "marker-optimal",
    }),
  );
  host.setAttribute(
    "aria-label",
    `Decile lift. The highest-risk decile churns at ${percent(rows[0]?.obsRate ?? 0, 0)}.`,
  );
}

export function renderDrivers(host: SVGSVGElement, drivers: Driver[]): void {
  const width = 720;
  const rowH = 32;
  const height = 20 + drivers.length * rowH;
  const padLeft = 168;
  host.setAttribute("viewBox", `0 0 ${width} ${height}`);
  host.replaceChildren();
  const max = Math.max(...drivers.map((driver) => driver.importance), 1e-6);
  drivers.forEach((driver, index) => {
    const y = 8 + index * rowH;
    host.append(text(0, y + 16, driver.label, "start"));
    const barW = ((width - padLeft - 12) * driver.importance) / max;
    host.append(node("rect", { x: padLeft, y: y + 4, width: Math.max(2, barW), height: 14, rx: 2, class: "bar bar-hot" }));
  });
  host.setAttribute("aria-label", "Top churn drivers by mean absolute contribution in the logistic model.");
}

export function nearestThreshold(points: CurvePoint[], fraction: number): CurvePoint {
  let best = points[0];
  let bestGap = Infinity;
  for (const point of points) {
    const gap = Math.abs(point.threshold - fraction);
    if (gap < bestGap) {
      best = point;
      bestGap = gap;
    }
  }
  return best;
}
