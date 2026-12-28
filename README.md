# Product Matching: Binary Classification with Class-Imbalance Handling

Decide whether two e-commerce listings describe the **same product** (`label` 1 = match, 0 = non-match),
and compare ways of handling the class imbalance: baseline, class weights, SMOTE and threshold tuning.

Built as part of an MSc Big Data and Business Intelligence project (University of Greenwich, 2024).

## Why this exists
A first attempt (TF-IDF on each column separately, then a tuned random forest) scored **73% accuracy but 0% recall on the
matching class**: it learned to answer "no match" for almost every pair, and accuracy hid the failure.
This notebook rebuilds the problem around **pair-level similarity features** and evaluates every model on the
metrics that matter for the match class: precision, recall, F1 and PR-AUC.

## Data
Web Data Commons large-scale product corpus, *computers* category
(<https://webdatacommons.org/largescaleproductcorpus/>):

| File | Role | Size |
|---|---|---|
| `computers_train_xlarge.json` | training pairs | not included (large; download from the source above) |
| `computers_gs.json` | held-out gold-standard validation set | 1,100 pairs: 800 non-matches, 300 matches |

Put both files in `My Drive` (Colab) or set `PM_TRAIN` / `PM_VAL` environment variables to their paths.

## Method
* **Features (13), per pair:** title / title-character / description / spec-table TF-IDF cosine similarity, title Jaccard,
  model-number overlap, brand known/match, price gap, title-length gap, same category. Vectorisers are fitted on training data only.
* **Models:** logistic regression, random forest, histogram gradient boosting, each as a baseline, with class weights, and with SMOTE.
  SMOTE sits inside the pipeline, so only training data is resampled.
* **Threshold tuning:** the decision threshold for the random forest is chosen on out-of-fold training predictions, then applied once to the validation set.

## Results (1,100-pair gold standard, match class)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|:--|--:|--:|--:|--:|--:|--:|
| LogReg (baseline) | 0.852 | 0.713 | 0.763 | 0.738 | 0.823 | 0.920 |
| LogReg + class weights | 0.775 | 0.553 | 0.927 | 0.692 | 0.799 | 0.912 |
| LogReg + SMOTE | 0.777 | 0.555 | 0.927 | 0.694 | 0.802 | 0.914 |
| **RandomForest (baseline)** | **0.924** | **0.858** | **0.863** | **0.860** | 0.923 | 0.964 |
| RandomForest + class weights | 0.922 | 0.864 | 0.847 | 0.855 | 0.924 | 0.963 |
| RandomForest + SMOTE | 0.899 | 0.757 | 0.927 | 0.834 | 0.926 | 0.967 |
| HistGradientBoosting + class weights | 0.850 | 0.660 | 0.927 | 0.771 | 0.893 | 0.956 |
| RandomForest + class weights @ threshold 0.38 | 0.914 | 0.806 | 0.900 | 0.850 | 0.924 | 0.963 |

Raw numbers: [`results/results.csv`](results/results.csv).

**Findings**
* Pair-level features fixed the original failure: the baseline random forest reaches 0.86 F1 on the match class.
* Rebalancing **trades precision for recall** rather than improving F1 here. For example, SMOTE lifts random-forest recall to 0.93 but drops precision to 0.76.
  Which trade-off is right depends on the cost of a missed match versus a false match.

**Caveats:** single run, one random seed, one validation set; the best model is picked by looking at that same set, so the figures are slightly optimistic.
A cross-validated comparison and a separate test split would be the next step.

## Run it
1. Open `notebooks/product_matching_imbalance.ipynb` in Google Colab (or Jupyter).
2. Make the two data files available (see *Data*), then **Runtime → Run all**. Set `TRAIN_SAMPLE = 20000` for a quick trial.
3. Outputs: a results table, `results.csv`, `results.md` and `confusion_matrices.png`.

```bash
pip install -r requirements.txt
```

## Not included
A multi-modal CNN + LSTM extension (images + text + structured attributes) is discussed in the project report as a design proposal; it is **not** implemented in this repository.
