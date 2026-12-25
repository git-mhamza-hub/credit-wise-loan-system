# Credit-Wise Loan System

A machine learning practice project that predicts whether a loan application will be approved.

## Dataset
`loan_approval_data.csv`: 1,000 rows and 20 columns, including income, credit score, DTI ratio, savings, loan amount and employment status. The target is `Loan_Approved`.

## Workflow
1. Filled missing values (mean for numerical, mode for categorical columns)
2. Exploratory data analysis
3. Label and one-hot encoding
4. Correlation heatmap
5. Train-test split (80/20) and feature scaling
6. Trained Logistic Regression, KNN and Naive Bayes
7. Feature engineering: replaced `Credit_Score` and `DTI_Ratio` with their squares

## Results (test set, after feature engineering)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.880 | 0.785 | 0.836 | 0.810 |
| Naive Bayes | 0.860 | 0.811 | 0.705 | 0.754 |
| KNN | 0.785 | 0.673 | 0.574 | 0.619 |

Logistic Regression has the best accuracy, recall and F1. Naive Bayes has the best precision.

## Known limitations and next steps
- Missing values in the target column are imputed; those rows should be dropped.
- Imputation and encoding happen before the train-test split (data leakage).
- Models are compared on the test set; cross-validation should be used instead.
- Outlier box plots should use numerical columns.

## Tech stack
Python, pandas (3.0+), NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter

## How to run
```bash
git clone https://github.com/git-mhamza-hub/credit-wise-loan-system.git
cd credit-wise-loan-system
pip install "pandas>=3" numpy scikit-learn matplotlib seaborn notebook
jupyter notebook code.ipynb
```

## Author
M. Hamza Hussain ([git-mhamza-hub](https://github.com/git-mhamza-hub))