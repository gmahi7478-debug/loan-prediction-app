import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -----------------------------
# 1. LOAD DATA
# -----------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

target_col = train.columns[-1]

X = train.drop(columns=[target_col])
y = train[target_col]

# -----------------------------
# 2. HANDLE CATEGORICAL
# -----------------------------
cat_cols = X.select_dtypes(include='object').columns

for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

    test[col] = test[col].astype(str)
    test[col] = test[col].map(lambda s: '<UNK>' if s not in le.classes_ else s)
    le.classes_ = np.append(le.classes_, '<UNK>')
    test[col] = le.transform(test[col])

# -----------------------------
# 3. FEATURE ENGINEERING
# -----------------------------
def create_features(df):
    df = df.copy()

    if 'annual_income' in df.columns:
        df['log_income'] = np.log(df['annual_income'] + 1)

    if 'annual_income' in df.columns and 'loan_amount' in df.columns:
        df['income_loan_ratio'] = df['annual_income'] / (df['loan_amount'] + 1)

    if 'installment' in df.columns and 'annual_income' in df.columns:
        df['emi_income_ratio'] = df['installment'] / (df['annual_income'] + 1)

    if 'credit_score' in df.columns:
        df['credit_score_scaled'] = df['credit_score'] / 850

    return df

X = create_features(X)
test = create_features(test)

# -----------------------------
# 4. STRATIFIED K-FOLD
# -----------------------------
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_scores = []
lgb_scores = []

test_preds_xgb = np.zeros(len(test))
test_preds_lgb = np.zeros(len(test))

# -----------------------------
# 5. TRAINING LOOP
# -----------------------------
for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
    print(f"\n🔥 Fold {fold}")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # Models
    xgb = XGBClassifier(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )

    lgb = LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )

    # Train
    xgb.fit(X_train_res, y_train_res)
    lgb.fit(X_train_res, y_train_res)

    # Predictions
    xgb_prob = xgb.predict_proba(X_val)[:, 1]
    lgb_prob = lgb.predict_proba(X_val)[:, 1]

    xgb_pred = (xgb_prob > 0.5).astype(int)
    lgb_pred = (lgb_prob > 0.5).astype(int)

    # AUC
    xgb_score = roc_auc_score(y_val, xgb_prob)
    lgb_score = roc_auc_score(y_val, lgb_prob)

    print("XGB AUC:", xgb_score)
    print("LGB AUC:", lgb_score)

    xgb_scores.append(xgb_score)
    lgb_scores.append(lgb_score)

    # -----------------------------
    # METRICS
    # -----------------------------
    print("\n📊 XGBoost Metrics")
    print("Accuracy:", accuracy_score(y_val, xgb_pred))
    print("Precision:", precision_score(y_val, xgb_pred))
    print("Recall:", recall_score(y_val, xgb_pred))
    print("F1 Score:", f1_score(y_val, xgb_pred))

    print("\n📊 LightGBM Metrics")
    print("Accuracy:", accuracy_score(y_val, lgb_pred))
    print("Precision:", precision_score(y_val, lgb_pred))
    print("Recall:", recall_score(y_val, lgb_pred))
    print("F1 Score:", f1_score(y_val, lgb_pred))

    # -----------------------------
    # CONFUSION MATRIX
    # -----------------------------
    cm_xgb = confusion_matrix(y_val, xgb_pred)
    cm_lgb = confusion_matrix(y_val, lgb_pred)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm_xgb, annot=True, fmt='d')
    plt.title(f"XGB Confusion Matrix - Fold {fold}")
    plt.show()

    plt.figure(figsize=(5,4))
    sns.heatmap(cm_lgb, annot=True, fmt='d')
    plt.title(f"LGB Confusion Matrix - Fold {fold}")
    plt.show()

    # -----------------------------
    # ROC CURVE
    # -----------------------------
    fpr_xgb, tpr_xgb, _ = roc_curve(y_val, xgb_prob)
    fpr_lgb, tpr_lgb, _ = roc_curve(y_val, lgb_prob)

    plt.figure(figsize=(6,5))
    plt.plot(fpr_xgb, tpr_xgb, label=f"XGB (AUC={xgb_score:.3f})")
    plt.plot(fpr_lgb, tpr_lgb, label=f"LGB (AUC={lgb_score:.3f})")
    plt.plot([0,1], [0,1], 'k--')
    plt.title(f"ROC Curve - Fold {fold}")
    plt.legend()
    plt.show()

    # Test predictions
    test_preds_xgb += xgb.predict_proba(test)[:, 1] / 5
    test_preds_lgb += lgb.predict_proba(test)[:, 1] / 5

# -----------------------------
# FINAL RESULTS
# -----------------------------
print("\n🔥 FINAL SCORES")
print("XGB Mean AUC:", np.mean(xgb_scores))
print("LGB Mean AUC:", np.mean(lgb_scores))

# -----------------------------
# ENSEMBLE
# -----------------------------
final_test = (0.6 * test_preds_xgb) + (0.4 * test_preds_lgb)

# -----------------------------
# SAVE SUBMISSION
# -----------------------------
submission = pd.DataFrame({
    "prediction": final_test
})
submission.to_csv("submission.csv", index=False)

print("✅ submission.csv created!")

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": xgb.feature_importances_
}).sort_values(by="importance", ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(data=importances.head(15), x="importance", y="feature")
plt.title("Top 15 Features (XGBoost)")
plt.show()

# -----------------------------
# SAVE MODELS
# -----------------------------
joblib.dump(xgb, "xgb_model.pkl")
joblib.dump(lgb, "lgb_model.pkl")