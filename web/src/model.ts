import type { Customer, Features, InspectorModel, Payload } from "./types";

const NUMERIC = ["tenure", "MonthlyCharges", "SeniorCitizen"] as const;

function halfEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function sigmoid(value: number): number {
  if (value >= 0) {
    const e = Math.exp(-value);
    return 1 / (1 + e);
  }
  const e = Math.exp(value);
  return e / (1 + e);
}

export function describe(model: InspectorModel, feature: string, value: number | string | null): string {
  if (feature === "tenure") {
    const months = halfEven(Number(value));
    const unit = months === 1 ? "month" : "months";
    return `Tenure: ${months} ${unit}`;
  }
  if (feature === "MonthlyCharges") return `Monthly charges: $${halfEven(Number(value))}`;
  if (feature === "SeniorCitizen") return Number(value) === 1 ? "Senior citizen" : "Not a senior citizen";
  if (value === null) return `${feature}: unknown`;
  return model.phrases[feature]?.[String(value)] ?? `${feature}: ${value}`;
}

function groupOf(featureName: string, categorical: string[]): string {
  if ((NUMERIC as readonly string[]).includes(featureName)) return featureName;
  let match = "";
  for (const name of categorical) {
    if (featureName.startsWith(name + "_") && name.length > match.length) match = name;
  }
  if (!match) throw new Error(`Cannot group ${featureName}`);
  return match;
}

function interpolate(x: number, xs: number[], ys: number[]): number {
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const span = xs[hi] - xs[lo];
  if (span === 0) return ys[lo];
  const weight = (x - xs[lo]) / span;
  return ys[lo] + weight * (ys[hi] - ys[lo]);
}

export type Explanation = { probability: number; up: string[]; down: string[] };

export function explain(model: InspectorModel, features: Features): Explanation {
  const categorical = model.categorical.map((spec) => spec.name);
  const transformed: number[] = [];
  for (const spec of model.numeric) {
    const raw = Number(features[spec.name as keyof Features]);
    transformed.push((raw - spec.mean) / spec.scale);
  }
  for (const spec of model.categorical) {
    const raw = features[spec.name as keyof Features];
    for (const category of spec.categories) transformed.push(raw === category ? 1 : 0);
  }
  let decision = model.intercept;
  const groups = new Map<string, number>();
  model.featureNames.forEach((name, index) => {
    const contribution = model.coefficients[index] * transformed[index];
    decision += contribution;
    const group = groupOf(name, categorical);
    groups.set(group, (groups.get(group) ?? 0) + contribution);
  });
  let score = decision;
  if (model.calibration.input === "probability") score = sigmoid(decision);
  const probability =
    model.calibration.method === "sigmoid"
      ? sigmoid(model.calibration.a * score + model.calibration.b)
      : interpolate(score, model.calibration.x, model.calibration.y);
  const entries = [...groups.entries()];
  const seen = new Set<string>();
  const up: string[] = [];
  const positive = [...entries].sort((a, b) => compareContribution(a, b, -1));
  for (const [feature, contribution] of positive) {
    if (contribution <= 1e-8) break;
    const phrase = describe(model, feature, features[feature as keyof Features]);
    if (seen.has(phrase)) continue;
    seen.add(phrase);
    up.push(phrase);
    if (up.length === 3) break;
  }
  const down: string[] = [];
  const negative = [...entries].sort((a, b) => compareContribution(a, b, 1));
  for (const [feature, contribution] of negative) {
    if (contribution >= -1e-8) break;
    const phrase = describe(model, feature, features[feature as keyof Features]);
    if (seen.has(phrase)) continue;
    seen.add(phrase);
    down.push(phrase);
    if (down.length === 3) break;
  }
  return { probability: Math.min(1, Math.max(0, probability)), up, down };
}

function compareContribution(a: [string, number], b: [string, number], direction: 1 | -1): number {
  const diff = a[1] - b[1];
  if (Math.abs(diff) > 1e-8) return direction * Math.sign(diff);
  if (a[0] < b[0]) return -1;
  if (a[0] > b[0]) return 1;
  return 0;
}

export function hydrateCustomers(payload: Payload): Customer[] {
  const columns = payload.customerSchema.columns;
  const categories = new Map(payload.inspectorModel.categorical.map((spec) => [spec.name, spec.categories]));
  const lexicon = payload.customerSchema.reasonLexicon;
  const primary = payload.scores[payload.meta.primaryScore];
  return payload.customers.map((row, index) => {
    const record = new Map<string, unknown>();
    columns.forEach((column, columnIndex) => record.set(column, row[columnIndex]));
    const features = {} as Features;
    for (const spec of payload.inspectorModel.numeric) {
      const key = spec.name as keyof Features;
      features[key] = Number(record.get(spec.name)) as never;
    }
    for (const [name, levels] of categories) {
      const coded = Number(record.get(name));
      const key = name as keyof Features;
      features[key] = (coded >= 0 ? levels[coded] : "Unknown") as never;
    }
    const up = (record.get("up") as number[]).map((item) => lexicon[item]);
    const down = (record.get("down") as number[]).map((item) => lexicon[item]);
    return {
      id: String(record.get("id")),
      y: Number(record.get("y")),
      p: Number(record.get("p")),
      index,
      primaryP: primary[index],
      features,
      up,
      down,
    };
  });
}

export function cloneFeatures(features: Features): Features {
  return { ...features };
}

export function sameFeatures(left: Features, right: Features): boolean {
  return (Object.keys(left) as (keyof Features)[]).every((key) => left[key] === right[key]);
}

const ADDONS: (keyof Features)[] = [
  "OnlineSecurity",
  "OnlineBackup",
  "DeviceProtection",
  "TechSupport",
  "StreamingTV",
  "StreamingMovies",
];

export function applyInternet(features: Features, internet: string): Features {
  const next = { ...features, InternetService: internet };
  if (internet === "No") {
    for (const key of ADDONS) next[key] = "No internet service" as never;
    return next;
  }
  for (const key of ADDONS) {
    if (next[key] === "No internet service") next[key] = "No" as never;
  }
  return next;
}
