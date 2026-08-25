---
noteId: "2fde52d0a03b11f196137964a8fd1063"
tags: []

---

# Worth Mailing

## The question

A charity sends 82,000 mailers. Each costs $2. Most households won't donate. The model's job is to rank who's worth contacting — but that ranking is only useful if the probabilities behind it are trustworthy. A score of 0.8 should mean an 80% chance of donating. Most models don't come close. This project measures that gap, applies three different fixes, and asks whether the improvement is worth the compute.

---

## Background

Direct mail is still one of the most effective channels in nonprofit fundraising. <a href="https://blog.crst.net/direct-mail-response-rates/">Response rates average 4.4%</a>, which sounds low until you compare it to email's sub-1%. For a charity working a lapsed-donor list, it can reach double digits. The math is simple: a higher response rate from a better-targeted list means fewer wasted mailings and more donations per dollar spent.

Targeting models are supposed to help with that. They assign each household a probability of donating, and you mail the ones above a certain threshold. The problem is that most of those probabilities are wrong in a predictable way.

Tree-based models like random forests and gradient boosting (XGBoost) are well-documented to be overconfident. A score of 0.8 often reflects a true likelihood closer to 0.6. <a href="https://mbrenndoerfer.com/writing/calibration-machine-learning-confidence-accuracy-ece">This happens because the training objective rewards ranking the right answer highest, not estimating how often the model will actually be right.</a> The model learns to discriminate, not to quantify uncertainty.

<a href="https://arxiv.org/pdf/2406.04068">This miscalibration is well-documented in the research literature</a>, but in practice most teams stop at accuracy or AUC and never check whether the probabilities themselves are reliable. For a mailing campaign where every send costs money, that's a problem. You're not just ranking — you're making a $2 decision per household, and the score is what you're trusting to make it.

Calibration methods (Platt scaling, isotonic regression, temperature scaling) can correct the gap after training, without changing the underlying model. This project applies all three to three models — logistic regression, random forest, and XGBoost — and measures whether the correction is worth the additional compute.

---

## The problem in plain terms

When a model predicts a 70% chance of donation, it should be right about 70% of the time across similar households. When it's not — when 70% really means 55% — the contact list it produces is mispriced. You're mailing people the model was overconfident about, and skipping people it was too dismissive of.

That mispricing has a dollar cost. At 10,000 pieces, the gap between a miscalibrated and a well-calibrated contact list in this study came to $84.61. Not a rounding error for a campaign running on thin margins.

---

## What this study does

Three models trained on the KDD98 charity mailing dataset (82,318 households, 1998 campaign, via <a href="https://www.openml.org/d/23517">OpenML ID 23517</a>):

- **Logistic regression** — well-calibrated by default, used as the baseline
- **Random forest** — overconfident, pushes probabilities toward 0 and 1
- **XGBoost** — also overconfident, different pattern from random forest

Each model is corrected with three calibration methods, producing a 3x4 comparison grid of reliability scores before and after.

Every training and calibration run is tracked for energy consumption using <a href="https://codecarbon.io">CodeCarbon</a>. The ECE improvement is then weighed against the compute cost — a tradeoff most calibration studies ignore.

---

## Results

Platt scaling on the random forest gave the best ECE-per-CO2 return: it cut Expected Calibration Error (ECE) by 0.0283, from 0.0334 to 0.0052, at a cost of 0.000261 grams of CO2. Isotonic regression on the same model reduced ECE further, to 0.0046, at a nearly identical compute cost, and isotonic beat Platt scaling on every model in the grid — on XGBoost, Platt actually made ECE worse (0.0096, up from 0.0068 uncalibrated) while isotonic brought it down to 0.0042. Temperature scaling pushed every model's ECE to roughly 0.385; the implementation here needs pre-sigmoid logits, not the post-sigmoid probabilities this pipeline exposes, so it doesn't translate to tabular classifiers built this way.

At a simulated 10,000-piece mailing budget, calibrating with isotonic regression cut **$84.61** off the uncalibrated contact list's cost. At 100,000 pieces, that gap scales to $846.10.

---

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/analysis.ipynb
```

The dataset fetches automatically from OpenML on first run.

---

## Dataset

KDD Cup 1998 direct mailing dataset. 82,318 household records from a veterans' charity campaign. Binary target: whether the household donated. <a href="https://www.openml.org/d/23517">OpenML ID 23517</a>.

Original competition: <a href="https://kdd.org/kdd-cup/view/kdd-cup-1998">KDD Cup 1998</a>

---

## About

Part of a portfolio focused on practical ML — where the question isn't just model accuracy but whether the output is trustworthy enough to act on, and at what cost.

<a href="https://tksluangrath.github.io">tksluangrath.github.io</a>