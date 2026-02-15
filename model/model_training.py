# ============================================================
# ML Assignment 2 - Model Training Script
# Dataset: Adult Census Income (UCI / OpenML)
# Task: Binary Classification - Predict whether income exceeds $50K/yr
# ============================================================

import numpy as np
import pandas as pd
import pickle
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

from sklearn.datasets import fetch_openml

# =================== Configuration ==========================
RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_ID = 1590  # Adult Census Income dataset on OpenML


# ================= Setup Directories =================
# Determine project root (parent of model/ directory)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
os.chdir(project_root)

os.makedirs('model', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 70)
print("ML ASSIGNMENT 2 - MODEL TRAINING PIPELINE")
print("Dataset: Adult Census Income (UCI)")
print("Task: Binary Classification (Income >50K vs <=50K)")
print("=" * 70)

# ================= STEP 1: Load Dataset =================
print("\n[1/6] Loading dataset from OpenML (data_id=1590)...")

csv_path = os.path.join('data', 'adult.csv')
try:
    if os.path.exists(csv_path):
        print(f"✔️ Dataset cached to {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        df = fetch_openml(data_id=1590, as_frame=True).frame
        df.to_csv(csv_path, index=False)
        print(f"✔️ Dataset cached to {csv_path}")

    print("✔️ Dataset loaded successfully!")
    print(f"🔹 Shape: {df.shape}")
    print(f"🔹 Features: {df.shape[1] - 1}")
    print(f"🔹 Instances: {df.shape[0]}")
except Exception as e:
    print("❌ ERROR loading dataset:", e)
    print("Please check your internet connection or download the dataset manually.")
    sys.exit(1)

#-------------------Step 2: Preprocess Dataset -------------------
print("\n[2/6] Preprocessing data...")

# Identify the target column (last column)
target_col = df.columns[-1]
print(f" Target column: {target_col}")
print(f" Target distribution:\n{df[target_col].value_counts().to_string()}")

# Separate features and target
X = df.drop(columns=[target_col]).copy()
y = df[target_col].copy()

# Convert category dtypes to string for proper handling
for col in X.columns:
    if X[col].dtype.name == 'category':
        X[col] = X[col].astype(str)

# Convert target to string
y = y.astype(str)

# Handle missing values: replace '?', 'nan', 'None' with NaN
X = X.replace(['?', 'nan', 'None', 'none', 'NaN'], np.nan)
initial_rows = len(X)
valid_mask = ~X.isna().all(axis=1)
X = X[valid_mask].reset_index(drop=True)
y = y[valid_mask].reset_index(drop=True)
print(f" Rows after removing missing values: {len(X)} (removed {initial_rows - len(X)})")

# Identify column types
cat_cols = []
num_cols = []

for col in X.columns:
    try:
        X[col] = pd.to_numeric(X[col])
        num_cols.append(col)
    except (ValueError, TypeError):
        cat_cols.append(col)

print(f" Categorical features ({len(cat_cols)}): {cat_cols}")
print(f" Numerical features ({len(num_cols)}): {num_cols}")
print(f" Total features: {len(cat_cols) + len(num_cols)}")


# Encode target variable
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
target_mapping = dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))
print(f" Target encoding: {target_mapping}")

# Label encode categorical features
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Scale numerical features
scaler = StandardScaler()
if num_cols:
    X[num_cols] = scaler.fit_transform(X[num_cols])

print(f" Preprocessing complete!")


# ================= STEP 3: Train-Test Split =================
print('\n[3/6] Splitting data into train and test sets...')

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

print(f' Training set: {X_train.shape[0]} samples')
print(f' Test set: {X_test.shape[0]} samples')
print(f' Class distribution (test): {np.bincount(y_test)}')

# Save test data for the Streamlit app upload feature
test_df = X_test.copy()
test_df['target'] = y_test
test_df.to_csv('data/test_data.csv', index=False)
print(f' Test data saved to data/test_data.csv')

# Save preprocessing objects
preprocessing_files = {
    'scaler': scaler,
    'label_encoders': label_encoders,
    'target_encoder': le_target,
    'feature_names': X.columns.tolist(),
    'cat_cols': cat_cols,
    'num_cols': num_cols
}

for name, obj in preprocessing_files.items():
    filepath = os.path.join('model', f'{name}.pkl')
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

print(f' Preprocessing objects saved to model/')


#================= STEP 4: Define Models =================
print("\n[4/6] Defining classification models...")

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver='lbfgs'
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=10,
        random_state=RANDOM_STATE
    ),
    'K-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=7,
        metric='minkowski'
    ),
    'Naive Bayes': GaussianNB(),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    'XGBoost': XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric='logloss'
    )
}

print(f"{len(models)} models configured.")
for name in models:
    print(f" - {name}")

# ===================== STEP 5: Train and Evaluate =====================
print("\n[5/6] Training and evaluating models...\n")

results = {}

for name, model in models.items():
    print(f" Training: {name}...")

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Get probability predictions for AUC calculation
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    # Calculate all 6 required evaluation metrics
    acc = round(accuracy_score(y_test, y_pred), 4)
    auc = round(roc_auc_score(y_test, y_prob), 4)
    prec = round(precision_score(y_test, y_pred, average='weighted'), 4)
    rec = round(recall_score(y_test, y_pred, average='weighted'), 4)
    f1 = round(f1_score(y_test, y_pred, average='weighted'), 4)
    mcc = round(matthews_corrcoef(y_test, y_pred), 4)

    # Confusion matrix and classification report
    cm = confusion_matrix(y_test, y_pred).tolist()
    cr = classification_report(
        y_test, y_pred,
        target_names=le_target.classes_,
        output_dict=True
    )

    # Store results
    results[name] = {
        'Accuracy': acc,
        'AUC': auc,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'MCC': mcc,
        'confusion_matrix': cm,
        'classification_report': cr
 }

    # Print metrics
    print(f"    Accuracy: {acc}")
    print(f"    AUC: {auc}")
    print(f"    Precision: {prec}")
    print(f"    Recall: {rec}")
    print(f"    F1 Score: {f1}")
    print(f"    MCC: {mcc}")

    # Save the trained model
    model_filename = name.lower().replace(' ', '_').replace('.', '-')
    model_path = os.path.join('model', f'{model_filename}.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"    Saved: {model_path}\n")

# =================== STEP 6: Save Results & Summary ===================
print("[6/6] Saving results and generating summary...\n")

# Save results to JSON
results_path = os.path.join('model', 'results.json')
with open(results_path, 'w') as f:
    json.dump(results, f, indent=4, default=str)
print(f" Results saved to {results_path}")

# ===== Print Console Summary Table =====
print("\n" + "=" * 100)
print(" MODEL COMPARISON TABLE")
print("=" * 100)
header = f"{'Model':<25} {'Accuracy':>10} {'AUC':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'MCC':>10}"
print(header)
print("-" * 95)
for name in results:
    m = results[name]
    row = (f"{name:<25} {m['Accuracy']:>10.4f} {m['AUC']:>10.4f} "
           f"{m['Precision']:>10.4f} {m['Recall']:>10.4f} "
           f"{m['F1']:>10.4f} {m['MCC']:>10.4f}")
    print(row)
print("=" * 100)


# ==== Print Markdown Table for README ====
print("\n")
print("MARKDOWN TABLE - Copy the table below into your README.md:")
print(" *" * 60)
print("| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |")
print("|---|---|---|---|---|---|---|")

for name in results:
    m = results[name]
    suffix = "(Ensemble)" if name in ['Random Forest', 'XGBoost'] else ""
    display_name = name + suffix
    print(f"| {display_name} | {m['Accuracy']:.4f} | {m['AUC']:.4f} | "
          f"{m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1']:.4f} | {m['MCC']:.4f} |")

print("\n")
print("= " * 70)
print("TRAINING COMPLETE!")
print("= " * 70)
print("Next steps:")
print("1. Copy the markdown table above into your README.md")
print("2. Test the Streamlit app: streamlit run app.py")
print("3. Push all files to GitHub")
print("4. Deploy on Streamlit Community Cloud")
