import type { ScoredRow } from "./types";

export type PolicyStats = {
  targeted: number;
  targetedShare: number;
  expectedProfit: number;
  realizedProfit: number;
  expectedSaves: number;
  roi: number | null;
};

export function breakEven(cost: number, saveRate: number, margin: number): number {
  if (!(saveRate > 0) || !(margin > 0)) return Number.POSITIVE_INFINITY;
  return cost / (saveRate * margin);
}

export function expectedValue(probability: number, saveRate: number, margin: number, cost: number): number {
  return probability * saveRate * margin - cost;
}

function summarize(rows: ScoredRow[], mask: boolean[], saveRate: number, margin: number, cost: number): PolicyStats {
  let targeted = 0;
  let expectedProfit = 0;
  let realizedProfit = 0;
  let expectedSaves = 0;
  for (let index = 0; index < rows.length; index += 1) {
    if (!mask[index]) continue;
    targeted += 1;
    const row = rows[index];
    expectedProfit += row.p * saveRate * margin - cost;
    realizedProfit += row.y * saveRate * margin - cost;
    expectedSaves += row.p * saveRate;
  }
  const spend = targeted * cost;
  return {
    targeted,
    targetedShare: rows.length ? targeted / rows.length : 0,
    expectedProfit,
    realizedProfit,
    expectedSaves,
    roi: spend > 0 ? expectedProfit / spend : null,
  };
}

export function thresholdMask(rows: ScoredRow[], threshold: number): boolean[] {
  return rows.map((row) => Number.isFinite(threshold) && row.p >= threshold);
}

export function topDecileMask(rows: ScoredRow[], count: number): boolean[] {
  const mask = rows.map(() => false);
  const k = Math.min(count, rows.length);
  const order = rows.map((row, index) => ({ index, p: row.p }));
  order.sort((a, b) => b.p - a.p || a.index - b.index);
  for (let index = 0; index < k; index += 1) mask[order[index].index] = true;
  return mask;
}

export function policyFromMask(
  rows: ScoredRow[],
  mask: boolean[],
  saveRate: number,
  margin: number,
  cost: number,
): PolicyStats {
  return summarize(rows, mask, saveRate, margin, cost);
}

export type CurvePoint = { threshold: number; profit: number; targeted: number };

export function profitCurve(rows: ScoredRow[], saveRate: number, margin: number, cost: number): CurvePoint[] {
  const sorted = rows.map((row) => row.p).sort((a, b) => a - b);
  const n = sorted.length;
  const suffixCount = new Array<number>(n + 1).fill(0);
  const suffixP = new Array<number>(n + 1).fill(0);
  for (let index = n - 1; index >= 0; index -= 1) {
    suffixCount[index] = suffixCount[index + 1] + 1;
    suffixP[index] = suffixP[index + 1] + sorted[index];
  }
  const points: CurvePoint[] = [];
  for (let step = 0; step <= 200; step += 1) {
    const threshold = step / 200;
    let lo = 0;
    let hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] < threshold) lo = mid + 1;
      else hi = mid;
    }
    const targeted = suffixCount[lo];
    points.push({
      threshold,
      targeted,
      profit: targeted ? suffixP[lo] * saveRate * margin - targeted * cost : 0,
    });
  }
  return points;
}
