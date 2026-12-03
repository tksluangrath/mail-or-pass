# Mail or Pass

A charity pays about $2 to mail each household, and most households will not donate. A model can score each household and help pick who to mail. But the scores are only useful if they are calibrated: a score of 0.8 should mean an 80% chance of donating.

This project checks how well calibrated three models are, tries three ways to fix them, and measures how much energy and CO2 each fix costs.

## What it does

- Loads the KDD Cup 1998 charity mailing dataset from OpenML (dataset ID 42343). It has 82,318 households, and about 11.8% of them donated.
- Trains three models: logistic regression, random forest, and XGBoost.
- Applies three calibration methods to each model: Platt scaling, isotonic regression, and temperature scaling.
- Scores each result with Expected Calibration Error (ECE), Brier score, and ROC-AUC. Lower ECE is better.
- Tracks energy use and CO2 for every training and calibration run with [CodeCarbon](https://codecarbon.io).
- Estimates the dollar cost of a 10,000-piece mailing chosen by an uncalibrated model versus a calibrated one.
- Includes a small Dash dashboard for exploring the data.

## Results

ECE on the test set (lower is better):

| Model | Uncalibrated | Platt | Isotonic | Temperature |
|-------|-------------|-------|----------|-------------|
| Logistic regression | 0.0056 | 0.0031 | 0.0029 | 0.3852 |
| Random forest | 0.0334 | 0.0052 | 0.0046 | 0.3857 |
| XGBoost | 0.0068 | 0.0096 | 0.0042 | 0.3852 |

- Isotonic regression gave the lowest ECE for every model.
- Platt scaling made XGBoost slightly worse.
- Platt scaling on the random forest gave the best ECE gain per gram of CO2. It cut ECE by 0.0283 for about 0.00027 g of CO2. The calibration cost is tiny at this data size.
- Temperature scaling made every model much worse. It expects raw logits, but this pipeline gives it probabilities, so it does not fit these models as written.
- The notebook picks the 10,000 top-scored households twice: once with uncalibrated logistic regression and once with isotonic-calibrated logistic regression. For each list, it uses that model's own probabilities to estimate the cost of mailing non-donors ($2 each). The uncalibrated estimate is $84.61 lower. The notebook prints this as `$-84.61` (uncalibrated minus calibrated). This is a gap between two estimates for two different lists. It is not a measured saving, and it is not checked against who actually donated.

## Project layout

```
notebooks/
  analysis.ipynb   The full study
  emissions.csv    CodeCarbon log from the runs
src/
  data.py          Loads the dataset and splits it into train, calibration, and test sets
  features.py      Fills missing values and encodes categories
requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run this from the repo root. `PYTHONPATH=.` lets the notebook import from `src`.

```bash
PYTHONPATH=. jupyter notebook notebooks/analysis.ipynb
```

The dataset downloads from OpenML the first time you run it.

## Data

KDD Cup 1998 direct mailing data from a veterans' charity. The target is whether a household donated. See [OpenML dataset 42343](https://www.openml.org/d/42343) and the [KDD Cup 1998 page](https://kdd.org/kdd-cup/view/kdd-cup-1998).

## License

MIT. See `LICENSE`.
