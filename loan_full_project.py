# Loan Approval Prediction - Full Project
# --------------------------------------
# Purpose: Load a loan dataset from a local folder, perform EDA, cleaning,
# feature engineering, build several classification models, evaluate them,
# and save the best model. The script auto-detects a CSV file in the
# specified data directory so you don't need to change filename by hand.

# Usage (in VS Code terminal):
# 1) create & activate venv
#    python -m venv venv
#    venv\Scripts\Activate.ps1     (PowerShell)
#    venv\Scripts\activate.bat     (CMD)
# 2) install packages
#    pip install pandas numpy matplotlib seaborn scikit-learn joblib
# 3) run
#    python loan_full_project.py

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import joblib

# -----------------------------
# Configuration
# -----------------------------
DATA_DIR = r"C:\kaggle\task2"   # <-- your folder where dataset is saved
OUTPUT_DIR = os.path.join(DATA_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 1) Auto-detect CSV in directory
# -----------------------------
csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV file found in {DATA_DIR}. Please put the dataset CSV there.")

data_path = csv_files[0]  # take the first CSV found
print(f"Using dataset: {data_path}")

# -----------------------------
# 2) Load dataset
# -----------------------------
df = pd.read_csv(data_path)
print("\nInitial shape:", df.shape)
print("Columns:\n", df.columns.tolist())

# -----------------------------
# 3) Quick data overview
# -----------------------------
print('\nSample rows:')
print(df.head())
print('\nInfo:')
print(df.info())
print('\nMissing values:')
print(df.isnull().sum())

# -----------------------------
# 4) Basic cleaning & target
# -----------------------------
# Many loan datasets use 'Loan_Status' or 'Loan_Status' as target. Try common names.
possible_targets = ['Loan_Status', 'loan_status', 'LoanStatus', 'status', 'Target']
target_col = None
for t in possible_targets:
    if t in df.columns:
        target_col = t
        break

if target_col is None:
    # if not found, assume last column is target
    target_col = df.columns[-1]
    print(f"Warning: Couldn't find common target names. Using last column as target: {target_col}")
else:
    print(f"Detected target column: {target_col}")

# Convert common target values to 0/1 if needed
if df[target_col].dtype == object:
    df[target_col] = df[target_col].str.strip()
    # common encodings: 'Y'/'N', 'Approved'/'Not Approved', 'Yes'/'No'
    mapping = {
        'Y':1, 'N':0, 'Yes':1, 'No':0, 'YES':1, 'NO':0,
        'Approved':1, 'Not Approved':0, 'Approved ':1, 'N ' :0
    }
    df[target_col] = df[target_col].map(mapping).fillna(df[target_col])

# If still object, label encode
if df[target_col].dtype == object:
    le_t = LabelEncoder()
    df[target_col] = le_t.fit_transform(df[target_col])

print('\nTarget distribution:')
print(df[target_col].value_counts(normalize=True))

# -----------------------------
# 5) Feature selection - drop ID-like cols
# -----------------------------
# heuristics: drop columns with unique values nearly equal to rows (likely IDs)
n_rows = df.shape[0]
unique_ratio = df.nunique() / n_rows
id_cols = unique_ratio[unique_ratio > 0.98].index.tolist()
# keep target even if it's unique ratio > threshold
id_cols = [c for c in id_cols if c != target_col]
print('\nDropping likely ID columns:', id_cols)

df = df.drop(columns=id_cols)

# -----------------------------
# 6) Separate features
# -----------------------------
X = df.drop(columns=[target_col])
y = df[target_col]

# identify numeric and categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
print('\nNumeric cols:', num_cols)
print('Categorical cols:', cat_cols)

# -----------------------------
# 7) Preprocessing pipelines
# -----------------------------
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', 'passthrough')  # we'll use OneHot in ColumnTransformer with sparse=False
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ],
    remainder='drop',
    sparse_threshold=0
)

# Because ColumnTransformer with passthrough for cat doesn't encode, we'll handle encoding after fit_transform

def preprocess_fit_transform(X_raw):
    # first apply num imputer+scaler and cat imputer
    X_tmp = preprocessor.fit_transform(X_raw)
    # ColumnTransformer returns numpy array; we need feature names
    # We'll create a DataFrame back with proper column names
    num_feat_names = num_cols
    cat_imputed = pd.DataFrame(X_tmp[:, len(num_cols):], columns=cat_cols)

    # One-hot encode categorical columns
    if len(cat_cols) > 0:
        cat_ohe = pd.get_dummies(cat_imputed, drop_first=True)
        X_num = pd.DataFrame(X_tmp[:, :len(num_cols)], columns=num_feat_names)
        X_final = pd.concat([X_num.reset_index(drop=True), cat_ohe.reset_index(drop=True)], axis=1)
    else:
        X_final = pd.DataFrame(X_tmp, columns=num_feat_names)

    return X_final

# test preprocess
X_processed = preprocess_fit_transform(X)
print('\nProcessed feature shape:', X_processed.shape)

# -----------------------------
# 8) Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
print('\nTrain size:', X_train.shape, 'Test size:', X_test.shape)

# -----------------------------
# 9) Train simple models
# -----------------------------
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    except Exception:
        auc = None
    results[name] = {'model': model, 'accuracy': acc, 'auc': auc}
    print(f"\nModel: {name}")
    print('Accuracy:', acc)
    if auc is not None:
        print('ROC AUC:', auc)
    print('Classification report:\n', classification_report(y_test, y_pred))

# -----------------------------
# 10) Choose best model by accuracy (or AUC if available)
# -----------------------------
best_name = max(results.keys(), key=lambda k: (results[k]['accuracy'], results[k]['auc'] or 0))
best_model = results[best_name]['model']
print(f"\nBest model: {best_name}")

# Save the model and preprocessor (we will save the preprocessor pipelines too)
joblib.dump(best_model, os.path.join(OUTPUT_DIR, 'best_model.joblib'))
joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, 'preprocessor.joblib'))
print('Saved best model and preprocessor to', OUTPUT_DIR)

# -----------------------------
# 11) Visualizations (saved to output folder)
# -----------------------------
sns.set()
# Target distribution
plt.figure(figsize=(6,4))
ax = sns.countplot(x=y)
ax.set_title('Target distribution')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'target_distribution.png'))
plt.close()

# Correlation heatmap for numeric columns
if len(num_cols) > 1:
    plt.figure(figsize=(8,6))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f')
    plt.title('Numeric features correlation')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'numeric_correlation.png'))
    plt.close()

# Feature importances if RandomForest used
if 'RandomForest' in results:
    rf = results['RandomForest']['model']
    try:
        importances = rf.feature_importances_
        feat_names = X_processed.columns
        fi = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(20)
        plt.figure(figsize=(8,6))
        sns.barplot(x=fi.values, y=fi.index)
        plt.title('Top 20 Feature Importances (RandomForest)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importances.png'))
        plt.close()
    except Exception:
        pass

print('Saved plots to', OUTPUT_DIR)

# -----------------------------
# 12) Quick predict function example
# -----------------------------
def predict_example(sample_dict):
    # sample_dict: {col: value, ...} keys should match original X columns
    sample_df = pd.DataFrame([sample_dict])
    # apply preprocessor transform (we need to mimic preprocess_fit_transform steps)
    X_tmp = preprocessor.transform(sample_df)
    num_part = X_tmp[:, :len(num_cols)]
    cat_imputed = pd.DataFrame(X_tmp[:, len(num_cols):], columns=cat_cols)
    if len(cat_cols) > 0:
        cat_ohe = pd.get_dummies(cat_imputed, drop_first=True)
        X_num = pd.DataFrame(num_part, columns=num_cols)
        X_final = pd.concat([X_num.reset_index(drop=True), cat_ohe.reset_index(drop=True)], axis=1)
        # align columns with training data
        X_final = X_final.reindex(columns=X_processed.columns, fill_value=0)
    else:
        X_final = pd.DataFrame(num_part, columns=num_cols)
    pred = best_model.predict(X_final)
    proba = None
    try:
        proba = best_model.predict_proba(X_final)[:,1]
    except Exception:
        pass
    return pred[0], (proba[0] if proba is not None else None)

print('\nExample prediction on first test row:')
example_input = X.iloc[0].to_dict()
try:
    pred_label, pred_proba = predict_example(example_input)
    print('Predicted:', pred_label, 'Proba:', pred_proba)
except Exception as e:
    print('Could not run example prediction (input alignment issue):', e)

print('\nAll done! Check the output folder for model and plots.')
