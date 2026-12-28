# Credit Card Fraud Detection

Detecting fraudulent credit card transactions in a highly imbalanced dataset using scikit-learn. The project compares a logistic regression baseline (1:1 undersampling) with a random forest (1:10 undersampling).

## Problem

Fraud is rare: only about 0.17% of transactions in this dataset are fraudulent. A model that always predicts "not fraud" would be about 99.8% accurate and useless, so accuracy is not a useful metric here. This project evaluates models on **precision, recall, F1 and ROC-AUC** for the fraud class.

## Dataset

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions made by European cardholders, of which 492 are fraudulent.

- `V1`-`V28`: anonymized features (PCA components)
- `Time`, `Amount`: transaction time and amount
- `Class`: target (1 = fraud, 0 = legitimate)

The data file is not included in this repository because of its size. To run the notebook, download the CSV from the link above and save it in the project folder as `datasetCreditCard.csv` (or change the filename in the first code cell).

## Approach

1. **Data checks:** no missing values; 1,081 duplicate rows removed (283,726 rows remain, 473 of them fraud).
2. **Split:** stratified 75/25 train/test split, so both sets keep the same fraud rate.
3. **Scaling:** `StandardScaler`, fitted on the training data only.
4. **Imbalance handling:** random undersampling of the legitimate class, applied to the **training set only**. The test set keeps the real-world class balance.
5. **Models:**
   - Model 1: logistic regression with 1:1 undersampling
   - Model 2: random forest with 1:10 undersampling

## Results

Evaluated on the same untouched test set (70,932 transactions, 118 of them fraud):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression, 1:1 undersampling | 0.033 | 0.907 | 0.064 | 0.974 |
| Random forest, 1:10 undersampling | 0.583 | 0.805 | 0.676 | 0.978 |

**Takeaways**

- The logistic regression catches about 91% of fraud but flags roughly 3,100 legitimate transactions as fraud, so its precision is only about 3%.
- The random forest cuts those false alarms to 68 while still catching about 80% of fraud, raising F1 from 0.06 to 0.68.
- Accuracy is not used for comparison, since the null accuracy is about 99.8%.

## Limitations and next steps

- The model and the sampling ratio changed between the two experiments, so the improvement can't be attributed to just one of them.
- Default hyperparameters and the default 0.5 decision threshold were used.
- Results come from a single train/test split.
- Next steps: try other model/ratio combinations, tune the threshold with a precision-recall curve, and test cross-validation, `class_weight`, and SMOTE.

## How to run

```bash
git clone https://github.com/[your-username]/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
jupyter notebook
```

Open `CreditCardFraud.ipynb` and run all cells.
