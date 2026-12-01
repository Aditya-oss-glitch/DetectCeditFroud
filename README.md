# Credit Card Fraud Detection

Educational machine-learning project that trains classifiers on historical European credit-card transactions and predicts whether a transaction is legitimate (0) or fraudulent (1).

This is a laboratory demonstration. It is not a real banking security system.

## 1. Project introduction

Banks need to flag stolen-card payments without blocking genuine customers. This project loads the public ULB/Kaggle credit-card file, explores it, trains five supervised classifiers, compares ways of handling the rare fraud class, tunes the selected model, and serves predictions in a Streamlit page.

The saved file `models/best_model.pkl` is a scikit-learn pipeline. At prediction time it applies the same imputation and scaling that were learned on the training data.

## 2. Problem statement

Given a transaction described by `Time`, `V1`–`V28`, and `Amount`, predict `Class`:

- 0 = legitimate
- 1 = fraudulent

This is supervised binary classification. Fraud is about 0.172% of the rows, so a model can look accurate while missing every fraud.

## 3. Objectives

- Explore the real transaction file and save the charts.
- Split the data without leakage, then scale using training rows only.
- Compare class weights and SMOTE. SMOTE is applied only to training rows.
- Train logistic regression, a decision tree, a random forest, a linear support vector machine, and AdaBoost.
- Score accuracy, precision, recall, F1, ROC-AUC, and precision-recall AUC.
- Choose the model with validation F1, not accuracy, then tune it with cross-validation on the training set.
- Evaluate the chosen model once on a held-out test set.
- Save the pipeline and expose it in a Streamlit dashboard.

## 4. Dataset description

Official dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group of Université Libre de Bruxelles (ULB), collected with Worldline.

Published contents:

- Card transactions by European cardholders in September 2013, covering two days.
- 284,807 transactions and 492 frauds (about 0.172%).
- `Time`: seconds since the first transaction in the file.
- `V1`–`V28`: principal components. The original merchant and cardholder fields were removed for confidentiality.
- `Amount`: transaction amount.
- `Class`: 0 legitimate, 1 fraud.

The copy used by this project was downloaded from the TensorFlow imbalanced-data tutorial mirror of that same CSV:

`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

`python main.py` prints whether the loaded file matches the published row count and fraud count. Those checks are computed from the CSV. They are not hardcoded predictions.

Reference: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi, “Calibrating Probability with Undersampling for Unbalanced Classification,” IEEE Symposium Series on Computational Intelligence, 2015.

## 5. Technologies used

- Python 3
- pandas, NumPy
- scikit-learn
- imbalanced-learn
- Matplotlib, Seaborn
- Streamlit
- joblib
- Jupyter Notebook (optional)

## 6. Project structure

```text
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv
├── models/
│   └── best_model.pkl
├── notebooks/
│   └── analysis.ipynb
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app/
│   └── app.py
├── tests/
│   └── test_fraud_pipeline.py
├── outputs/
│   ├── confusion_matrix.png
│   ├── correlation_matrix.png
│   ├── model_comparison.png
│   └── metrics.json
├── requirements.txt
├── README.md
└── main.py
```

`src/config.py` holds the shared paths and the random seed (`42`). `main.py` runs exploration and training. The Streamlit app only reads the CSV, the metrics file, and the saved pipeline.

## 7. Installation instructions

From the project folder:

```bash
cd credit-card-fraud-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

## 8. How to download and place the dataset

The file must be named `creditcard.csv` and placed in `data/`.

Option A, Kaggle (official page, free account required):

1. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv`.
3. Move it to `credit-card-fraud-detection/data/creditcard.csv`.

Option B, the TensorFlow mirror of the same file:

```bash
curl -L -o data/creditcard.csv \
  https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

Do not replace this file with generated data. The header must contain `Time`, `V1` through `V28`, `Amount`, and `Class`.

## 9. How to run the project

Train and write the charts, metrics, and model:

```bash
source .venv/bin/activate
python main.py
```

Exploration only, or training only:

```bash
python main.py --step eda
python main.py --step train
```

Score the saved model on the held-out test split again:

```bash
python main.py --step evaluate
```

Score one real legitimate row and one real fraudulent row:

```bash
python -m src.predict --demo
```

Open the dashboard:

```bash
streamlit run app/app.py
```

Run the automated unit and dashboard smoke tests:

```bash
python -m unittest discover -s tests -v
```

Optional notebook:

```bash
jupyter notebook notebooks/analysis.ipynb
```

The first training run can take several minutes. The random seed is 42.

## 10. ML algorithms used

All five models are trained on the same stratified fit split and compared on the validation split.

| Model | Setup used here |
| --- | --- |
| Logistic Regression | L2 logistic regression. The main run uses `class_weight="balanced"`. |
| Decision Tree | Depth-limited tree with `class_weight="balanced"`. |
| Random Forest | 50 trees, depth limit 12, `class_weight="balanced_subsample"`. |
| Support Vector Machine | `LinearSVC`. A kernel SVM on the full file is too slow for a lab machine. `dual=False` because there are many more rows than columns. |
| AdaBoost | 40 stumps. Scikit-learn AdaBoost has no `class_weight`, so training uses balanced sample weights. |

Imbalance comparison, validation only:

- Logistic regression with no rebalancing.
- Logistic regression with class weights.
- Logistic regression after SMOTE on the training portion only. Validation and test rows are not oversampled. SMOTE is not part of the saved pipeline.

The model with the best validation F1 (then PR-AUC, recall, and precision) is tuned with `RandomizedSearchCV`. Scoring is F1. Cross-validation is a shuffled 3-fold `StratifiedKFold` on the training set. The test set is not used to choose parameters. The winning pipeline is refit on the full training set and saved.

Parameters that may be searched:

- Logistic regression: `C`, `class_weight`
- Decision tree: `max_depth`, `min_samples_leaf`, `class_weight`
- Random forest: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`
- Linear SVM: `C`
- AdaBoost: `n_estimators`, `learning_rate`

## 11. Evaluation metrics

- Accuracy: share of all rows predicted correctly. High scores are easy when almost every row is legitimate.
- Precision: share of fraud alerts that are real frauds.
- Recall: share of real frauds that were caught.
- F1-score: balance of precision and recall. This is the selection metric.
- ROC-AUC: ranking quality across decision thresholds.
- Precision-recall AUC: more informative than ROC-AUC when the positive class is rare. The dataset authors recommend it.

The confusion matrix, classification report, ROC curve, and precision-recall curve are saved for the final model on the test set. Comparison charts use the validation set, because that is the set used to choose the model.

## 12. Results

Measured on this machine from `data/creditcard.csv`. Displayed values are rounded from `outputs/metrics.json`. Retrain with `python main.py` to regenerate them. They are not typed in by hand.

<!-- RESULTS_START -->
The loaded file matches the published ULB/Kaggle counts: 284,807 transactions, 492 frauds (0.172749%). There are no missing values. 1,081 exact duplicate rows were removed before the split.

Validation comparison (model selection):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9737 | 0.0542 | 0.8947 | 0.1023 | 0.9749 |
| Decision Tree | 0.9887 | 0.1095 | 0.8026 | 0.1927 | 0.8995 |
| Random Forest | 0.9996 | 0.9143 | 0.8421 | 0.8767 | 0.9551 |
| Support Vector Machine | 0.9789 | 0.0669 | 0.8947 | 0.1244 | 0.9736 |
| AdaBoost | 0.9773 | 0.0623 | 0.8947 | 0.1165 | 0.9696 |

Random Forest was selected. It had the highest validation F1 (0.8767), with precision 0.9143 and recall 0.8421. Logistic regression, the linear SVM, and AdaBoost caught about 89% of validation frauds but raised many false alarms, so their F1 scores stayed near 0.10–0.12.

Logistic regression imbalance check on the same validation split:

| Strategy | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| No rebalancing | 0.9994 | 0.9123 | 0.6842 | 0.7820 | 0.9685 |
| Class weights | 0.9737 | 0.0542 | 0.8947 | 0.1023 | 0.9749 |
| SMOTE (training rows only) | 0.9715 | 0.0508 | 0.9079 | 0.0962 | 0.9732 |

For this linear model, class weights and SMOTE raised recall and destroyed precision. The saved model is the tuned random forest, which uses `class_weight="balanced_subsample"`.

`RandomizedSearchCV` on the training set (3 stratified folds, F1 scoring, test set excluded) chose `n_estimators=40`, `max_depth=20`, `min_samples_leaf=4`, `max_features="sqrt"`. Mean cross-validated F1 was 0.8422.

Held-out test result for that tuned model (95 frauds, 56,651 legitimate transactions):

| Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9995 | 0.9467 | 0.7474 | 0.8353 | 0.9295 | 0.8087 |

Test confusion matrix: 56,647 true negatives, 4 false alarms, 24 missed frauds, 71 caught frauds.
<!-- RESULTS_END -->

## 13. Limitations

- The page is a teaching demo, not a payment-authorization system.
- `V1`–`V28` cannot be interpreted as merchant, country, or card number.
- The file is from two days in 2013. Fraud patterns change.
- A single validation split has sampling noise. Tuning reduces that for the chosen model, but the five-model comparison is one split.
- The linear SVM does not produce a probability. The app shows a probability only when the saved model supports `predict_proba`.
- The decision threshold is the model default. It is not tuned for a bank’s cost of a false alarm versus a missed fraud.
- SMOTE creates synthetic training rows. Those rows are never written back to `creditcard.csv` and are never used as test data.

## 14. Future scope

- Choose the decision threshold from the cost of false alarms and missed frauds.
- Calibrate probabilities.
- Try gradient-boosted trees.
- Explain individual alerts with feature attribution.
- Retrain on a more recent, permissioned transaction stream.
- Monitor the fraud rate over time so an old model is not left in place after behavior changes.
