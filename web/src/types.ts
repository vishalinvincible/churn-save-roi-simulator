export type ScoreKey = "logisticRaw" | "logisticCal" | "gbdtRaw" | "gbdtCal";

export type Metrics = {
  rocAuc: number;
  prAuc: number;
  brier: number;
  logLoss: number;
};

export type ModelBlock = {
  key: string;
  label: string;
  backend: string;
  calibrationMethod: "sigmoid" | "isotonic";
  validationBrier: { sigmoid: number; isotonic: number };
  uncalibrated: Metrics;
  calibrated: Metrics;
};

export type PolicyBlock = {
  targeted: number;
  targetedShare: number;
  expectedProfit: number;
  realizedProfit: number;
  expectedSaves: number;
  roi: number | null;
};

export type Bin = {
  lo: number;
  hi: number;
  count: number;
  meanPred: number | null;
  obsRate: number | null;
};

export type Decile = {
  decile: number;
  count: number;
  meanPred: number;
  obsRate: number;
  lift: number;
};

export type Driver = {
  feature: string;
  label: string;
  importance: number;
  share: number;
  detail: string;
};

export type NumericSpec = { name: string; mean: number; scale: number };
export type CategoricalSpec = { name: string; categories: string[] };

export type Calibration =
  | { method: "sigmoid"; input: "decision" | "probability"; a: number; b: number }
  | { method: "isotonic"; input: "decision" | "probability"; x: number[]; y: number[] };

export type InspectorModel = {
  label: string;
  numeric: NumericSpec[];
  categorical: CategoricalSpec[];
  featureNames: string[];
  intercept: number;
  coefficients: number[];
  calibration: Calibration;
  phrases: Record<string, Record<string, string>>;
};

export type Payload = {
  meta: {
    title: string;
    author: string;
    authorUrl: string;
    seed: number;
    datasetName: string;
    datasetMirror: string;
    datasetLicense: string;
    datasetNote: string;
    gbdtBackend: string;
    primaryModel: "logistic" | "gbdt";
    primaryScore: ScoreKey;
    droppedFeatureReason: string;
  };
  summary: {
    rows: number;
    churners: number;
    churnRate: number;
    blankTotalChargesFilled: number;
    train: number;
    validation: number;
    test: number;
    trainChurnRate: number;
    validationChurnRate: number;
    testChurnRate: number;
    topDecileCount: number;
    featureCount: number;
  };
  assumptions: {
    V: number;
    C: number;
    r: number;
    pStar: number | null;
    note: string;
  };
  models: { logistic: ModelBlock; gbdt: ModelBlock };
  check: {
    V: number;
    C: number;
    r: number;
    pStar: number | null;
    score: ScoreKey;
    doNothing: PolicyBlock;
    everyone: PolicyBlock;
    topDecile: PolicyBlock;
    optimal: PolicyBlock;
  };
  calibrationCurves: Record<ScoreKey, Bin[]>;
  deciles: Record<ScoreKey, Decile[]>;
  drivers: Driver[];
  driverNote: string;
  scores: { y: number[] } & Record<ScoreKey, number[]>;
  inspectorModel: InspectorModel;
  customerSchema: { columns: string[]; reasonLexicon: string[] };
  customers: unknown[][];
};

export type Features = {
  tenure: number;
  MonthlyCharges: number;
  SeniorCitizen: number;
  gender: string;
  Partner: string;
  Dependents: string;
  PhoneService: string;
  MultipleLines: string;
  InternetService: string;
  OnlineSecurity: string;
  OnlineBackup: string;
  DeviceProtection: string;
  TechSupport: string;
  StreamingTV: string;
  StreamingMovies: string;
  Contract: string;
  PaperlessBilling: string;
  PaymentMethod: string;
};

export type Customer = {
  id: string;
  y: number;
  p: number;
  index: number;
  primaryP: number;
  features: Features;
  up: string[];
  down: string[];
};

export type ScoredRow = { p: number; y: number };
