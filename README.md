# Churn Analysis

Predicting telecom customer churn from account and usage data, comparing three classifiers on a held-out split.

## Data

Kaggle "Customer Churn Prediction 2020" dataset, included in this repo:

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 4,250 | Customer features plus `churn` target |
| `test.csv` | 750 | Customer features with `id` for submission |
| `sampleSubmission.csv` | — | Submission format (`id`, `churn`) |

Features cover account length, area code, international and voice-mail plans, voicemail count, day/evening/night/international minutes, calls and charges, and customer-service call count.

## Approach (`Churn Analysis.ipynb`)

1. **Exploration** — distributions and churn breakdowns with Matplotlib and Seaborn.
2. **Preprocessing** — categorical encoding (`category_encoders`, one-hot), MinMax scaling, train/test split, and SMOTE oversampling for the imbalanced churn class.
3. **Models compared** — Support Vector Classifier (RBF), Random Forest, and XGBoost (`max_depth=7`, `n_estimators=200`, `learning_rate=0.01`).
4. **Evaluation** — accuracy, classification report, confusion matrix, and Cohen's kappa; XGBoost predictions on `test.csv` form the submission.

## Results (held-out split, 1,275 customers)

| Model | Accuracy | Churn recall | Cohen's kappa |
|---|---|---|---|
| SVC (RBF) | 0.869 | 0.06 | 0.096 |
| Random Forest | 0.934 | 0.52 | 0.649 |
| XGBoost | 0.933 | 0.51 | 0.641 |

Random Forest scored highest overall; all models find churners harder to catch than non-churners, which is why churn recall and kappa are reported alongside accuracy.

## Run

The notebook was written for Kaggle (data under `/kaggle/input/customer-churn-prediction-2020/`). Locally, point the `read_csv` paths at this repo's `train.csv` / `test.csv`, then:

```bash
pip install pandas numpy matplotlib seaborn category-encoders imbalanced-learn scikit-learn xgboost jupyter
jupyter notebook "Churn Analysis.ipynb"
```

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn (SMOTE), Seaborn, Matplotlib.
