# Churn & Save-Offer ROI Simulator

Calibrated churn probabilities, tied to a save-offer P&L.

Most churn work stops at ROC-AUC in a notebook. The money is lost later, when a team picks an arbitrary cutoff, skips probability calibration, or gives a discount to customers who would have stayed. This project connects a calibrated churn score to an explicit offer decision.

Built by [Vishal Mehta](https://vishalmehta.me). Data strategy, analytics, and ML that move the business, and the teams to run them.

## Bottom line

On the public IBM telco churn sample (7,043 customers, 26.5% churn), the held-out test set has 1,409 customers. Under illustrative assumptions (annual margin $600, offer cost $50, save rate 25%), the break-even cutoff is a churn probability of 0.333.

| Policy | Customers | Expected profit | Holdout backtest |
| --- | ---: | ---: | ---: |
| Do nothing | 0 | $0 | $0 |
| Target everyone | 1,409 | -$14,616 | -$14,350 |
| Top decile | 141 | +$9,967 | +$8,700 |
| Profit-optimal cutoff | 550 | +$18,105 | +$15,850 |

Expected profit sums `p × r × V - C` over the targeted customers. The holdout backtest uses the actual churn label instead of `p`: a targeted churner contributes `r × V - C`, and a targeted stayer costs `C`. These figures are decision math on a public dataset. They are not a client result.

The highest-risk decile from the calibrated LightGBM scores churns at 74.5%. The lowest-risk decile churns at 2.9%.

## What you can do in the app

The static app has three views.

1. **P&L & Cutoff.** Move margin, offer cost, save rate, and the score threshold. The break-even cutoff is `p* = C / (r × V)`. A profit curve shows expected value from 0% to 100%, with your cutoff and the profit-optimal cutoff marked.
2. **Model Reality Check.** Logistic regression against LightGBM, uncalibrated against calibrated, with ROC-AUC, PR-AUC, Brier score, log loss, a reliability plot, decile lift, and plain-English drivers.
3. **Single-Customer What-If.** Pick a holdout customer and move tenure, contract, monthly charges, internet, tech support, payment method, and paperless billing. The calibrated logistic score, the reason codes, and the offer decision update in the browser.

## Test-set model scores

Calibration method is chosen on the validation split by Brier score, before the test set is scored. Isotonic won that comparison for both models. It did not improve Brier score on the test set. A flexible calibrator can fit noise in 1,409 validation rows. The app says so.

| Model | ROC-AUC | PR-AUC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression, uncalibrated | 0.830 | 0.616 | 0.142 | 0.434 |
| Logistic regression, isotonic | 0.829 | 0.598 | 0.146 | 0.462 |
| LightGBM, uncalibrated | 0.834 | 0.631 | 0.140 | 0.429 |
| LightGBM, isotonic | 0.832 | 0.609 | 0.141 | 0.451 |

LightGBM is the simulator model because its calibrated validation Brier score is 0.1267, against 0.1271 for logistic regression. The what-if inspector uses the calibrated logistic model so a browser can recompute the score from exported weights. No server is required.

## Reproduce

Install [uv](https://docs.astral.sh/uv/) and Node.js 20 or newer.

```bash
uv sync
uv run churn-save download
uv run churn-save train
uv run pytest
cd web && npm install && npm run dev
```

`uv sync` creates `.venv/` with the runtime and test dependencies. `uv run churn-save download` fetches the IBM sample CSV into `data/raw/` and checks its sha256. `uv run churn-save train` fits the models, calibrates them on the validation split, and writes `web/public/data/simulator-data.json`. `uv run pytest` runs the suite. `npm run dev` serves the app at `http://127.0.0.1:5173`.

The same steps are available as `make setup`, `make data`, `make train`, `make test`, and `make web`. `make web-build` writes a static site to `web/dist/`.

The trained JSON is already committed and is under 1 MB, so the app runs before you retrain. Raw data and `.venv/` stay out of git.

## Project structure

```text
src/churn_save/     download, clean, split, train, calibrate, export
tests/              cleaning, leakage, P&L math, JSON contract
web/                Vite + TypeScript app, no server
web/public/data/    simulator JSON the browser reads
```

## Methodology

The sample is the public IBM telco customer churn file, fetched from the [telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) mirror (Apache-2.0) and checked against a known sha256. Eleven customers have tenure 0 and a blank `TotalCharges`. Those values are filled with 0. `TotalCharges` is not a model feature, because it mostly restates tenure times monthly charges.

The split is stratified 60% train, 20% validation, 20% test, seed 42. Standard scaling and one-hot categories are fit on the training split only. Logistic regression is an L2 baseline. The regularization strength is chosen by validation log loss. LightGBM is the challenger, with early stopping on the validation split. If LightGBM cannot train, the pipeline falls back to scikit-learn's histogram gradient boosting and labels that fallback in the JSON.

Each model is calibrated on the validation split with both sigmoid (Platt) and isotonic regression. The lower validation Brier score is kept. Metrics, the reliability curve, the decile table, and the profit curve use the test split only.

Reason codes are grouped contributions from the logistic model, written as plain feature states. A positive contribution is listed under "pushes risk up". Global drivers use the same contributions. They are associations. Monthly charges move together with fiber optic service, so the charge weight can point the opposite way from the fiber level. That is not a reason to change the bill.

The offer math treats the save rate `r` as a constant. It is not estimated from this dataset.

## Honest limits

A churn score is a propensity, not a causal uplift. It estimates who is likely to leave if you do nothing. It does not estimate who will stay because you made an offer. Before spending money on a retention offer, measure `r` with a randomized holdout: offer the discount to a random part of the targeted group, hold the rest out, and estimate the save rate from the difference.

Isotonic calibration won on the validation split and did not help on the test split. Rank metrics barely move, because a monotone map does not create new ordering, and isotonic ties can nudge ROC-AUC slightly. The profitable decision in this sample is the cutoff, not the choice of calibrator.

The economics in the app are illustrative defaults. Change them. They are not a quote and not your P&L.

## License

MIT. Copyright (c) 2026 Vishal Mehta. See [LICENSE](LICENSE).

Want to see how this works on your own data? [Book a free 20-minute call to compare notes.](https://vishalmehta.me)
