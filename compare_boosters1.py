#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Microsoft Security Incident Prediction — Manual Baselines (Single File)
---------------------------------------------aa------------------------
Usage:
  python ms_sec_incident_baseline_manual.py --train train.csv --test test.csv --target IncidentGrade

Notes:
- No scikit-learn. Models are implemented from scratch with NumPy.
- Categorical handling: top-K one-hot per categorical column (rare → OTHER). Numeric left as-is.
- Timestamp is parsed to unix epoch seconds.
- Target: by default maps IncidentGrade == "TruePositive" → 1, everything else → 0.
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix.
- Two models: Logistic Regression (gradient descent) and Gradient Boosting (decision stumps, logistic loss).

Author: ChatGPT (manual implementation)
"""
import argparse
import math
import sys
import time
import json
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import pandas as pd


# ---------------------- Utilities ----------------------
def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def is_number_series(s: pd.Series) -> bool:
    coerced = pd.to_numeric(s, errors="coerce")
    return coerced.notna().mean() >= 0.95


def parse_timestamp_to_epoch(col: pd.Series) -> pd.Series:
    def _to_epoch(x):
        if pd.isna(x):
            return np.nan
        try:
            return pd.to_datetime(x, utc=True).value // 10**9
        except Exception:
            try:
                return int(x)
            except Exception:
                return np.nan
    return col.apply(_to_epoch)


# ---------------------- Preprocessor ----------------------
class Preprocessor:
    def __init__(self, top_k_per_cat=30, drop_high_cardinality=True, high_cardinality_threshold=5000):
        self.top_k_per_cat = top_k_per_cat
        self.drop_high_cardinality = drop_high_cardinality
        self.high_cardinality_threshold = high_cardinality_threshold
        self.num_cols_ = []
        self.cat_cols_ = []
        self.cat_maps_ = {}
        self.means_ = None
        self.stds_ = None
        self.feature_names_ = None

        self.id_like_cols = set("""
Id IncidentId AlertId DetectorId DeviceId Sha256 IpAddress Url AccountSid AccountUpn AccountObjectId AccountName
DeviceName NetworkMessageId EmailClusterId RegistryKey RegistryValueName RegistryValueData ApplicationId ApplicationName
OAuthApplicationId ThreatFamily FileName FolderPath ResourceIdName ResourceType
""".split())

    def _prepare_dataframe(self, df):
        df = df.copy()
        if "Timestamp" in df.columns:
            df["Timestamp_epoch"] = parse_timestamp_to_epoch(df["Timestamp"])
        return df

    def fit(self, df, target_col):
        df = self._prepare_dataframe(df)
        feature_cols = [c for c in df.columns if c != target_col]
        feature_cols = [c for c in feature_cols if c not in self.id_like_cols]

        self.num_cols_ = []
        self.cat_cols_ = []
        for c in feature_cols:
            if c == "Timestamp":
                continue
            s = df[c]
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or is_number_series(s):
                self.num_cols_.append(c)
            else:
                nunq = s.nunique(dropna=True)
                if self.drop_high_cardinality and nunq > self.high_cardinality_threshold:
                    continue
                self.cat_cols_.append(c)

        for c in self.cat_cols_:
            vc = df[c].astype(str).fillna("NA").value_counts(dropna=False)
            top_cats = list(vc.head(self.top_k_per_cat).index)
            self.cat_maps_[c] = {cat: i for i, cat in enumerate(top_cats)}

        X_num = []
        for c in self.num_cols_:
            col = pd.to_numeric(df[c], errors="coerce")
            X_num.append(col.values.reshape(-1, 1))
        X_num = np.hstack(X_num) if X_num else np.zeros((len(df), 0))

        self.means_ = np.nanmean(X_num, axis=0) if X_num.size else None
        self.stds_ = np.nanstd(X_num, axis=0) if X_num.size else None
        if self.stds_ is not None:
            self.stds_[self.stds_ == 0] = 1.0

        feat_names = []
        feat_names.extend(self.num_cols_)
        for c in self.cat_cols_:
            mapping = self.cat_maps_[c]
            for cat in mapping.keys():
                feat_names.append(f"{c}=={cat}")
            feat_names.append(f"{c}==OTHER")
        self.feature_names_ = feat_names
        return self

    def transform(self, df):
        df = self._prepare_dataframe(df)

        X_num = []
        for c in self.num_cols_:
            col = pd.to_numeric(df[c], errors="coerce").astype(float)
            X_num.append(col.values.reshape(-1, 1))
        X_num = np.hstack(X_num) if X_num else np.zeros((len(df), 0))

        if X_num.size and self.means_ is not None:
            X_num = X_num.copy()
            for j in range(X_num.shape[1]):
                col = X_num[:, j]
                col[np.isnan(col)] = self.means_[j]
                X_num[:, j] = (col - self.means_[j]) / self.stds_[j]

        X_cat_list = []
        for c in self.cat_cols_:
            mapping = self.cat_maps_[c]
            topk = len(mapping)
            onehot = np.zeros((len(df), topk + 1))
            vals = df[c].astype(str).fillna("NA").values
            for i, v in enumerate(vals):
                idx = mapping.get(v, topk)
                onehot[i, idx] = 1.0
            X_cat_list.append(onehot)

        X_cat = np.hstack(X_cat_list) if X_cat_list else np.zeros((len(df), 0))
        return np.hstack([X_num, X_cat])

    def fit_transform(self, df, target_col):
        self.fit(df, target_col)
        return self.transform(df)


# ---------------------- Target Mapping ----------------------
def default_target_map(series):
    return (series.astype(str).str.strip().str.lower() == "truepositive").astype(int).values


# ---------------------- Metrics ----------------------
def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1 / (1 + np.exp(-z))


def accuracy_score(y, ypred):
    return (y == ypred).mean()


def precision_recall_f1(y, ypred):
    tp = np.sum((y == 1) & (ypred == 1))
    fp = np.sum((y == 0) & (ypred == 1))
    fn = np.sum((y == 1) & (ypred == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2*precision*recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1, tp, fp, fn


def roc_auc_score_manual(y, score):
    desc = np.argsort(-score)
    y = y[desc]
    score = score[desc]

    distinct = np.where(np.diff(score))[0]
    thresholds = np.r_[distinct, len(y)-1]

    tps = np.cumsum(y)[thresholds]
    fps = 1 + thresholds - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    P = y.sum()
    N = len(y) - P
    if P == 0 or N == 0:
        return 0.0

    tpr = tps / P
    fpr = fps / N

    return float(np.trapezoid(tpr, fpr))


def pr_auc_score_manual(y, score):
    desc = np.argsort(-score)
    y = y[desc]
    score = score[desc]

    tp = 0
    fp = 0
    prev = -np.inf
    precisions = []
    recalls = []
    total_pos = y.sum()
    if total_pos == 0:
        return 0.0

    for i in range(len(y)):
        if score[i] != prev:
            if i != 0:
                precisions.append(tp / (tp + fp))
                recalls.append(tp / total_pos)
            prev = score[i]
        if y[i] == 1:
            tp += 1
        else:
            fp += 1

    precisions.append(tp / (tp + fp))
    recalls.append(tp / total_pos)

    order = np.argsort(recalls)
    return float(np.trapezoid(np.array(precisions)[order], np.array(recalls)[order]))


def confusion_matrix_manual(y, ypred):
    tp = int(np.sum((y == 1) & (ypred == 1)))
    tn = int(np.sum((y == 0) & (ypred == 0)))
    fp = int(np.sum((y == 0) & (ypred == 1)))
    fn = int(np.sum((y == 1) & (ypred == 0)))
    return np.array([[tn, fp], [fn, tp]])


# ---------------------- Logistic Regression ----------------------
class LogisticRegressionGD:
    def __init__(self, lr=0.1, epochs=200, l2=1e-3):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = None

    def fit(self, X, y):
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        self.w = np.zeros(d+1)

        for _ in range(self.epochs):
            logits = Xb @ self.w
            p = sigmoid(logits)
            grad = Xb.T @ (p - y) / n
            grad[:-1] += self.l2 * self.w[:-1]
            self.w -= self.lr * grad

    def predict_proba(self, X):
        n = X.shape[0]
        Xb = np.hstack([X, np.ones((n, 1))])
        return sigmoid(Xb @ self.w)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ---------------------- Gradient Boosting Stumps ----------------------
class DecisionStump:
    def __init__(self, f=None, thr=0, vL=0, vR=0):
        self.f = f
        self.thr = thr
        self.vL = vL
        self.vR = vR

    def predict(self, X):
        mask = X[:, self.f] <= self.thr
        return np.where(mask, self.vL, self.vR)


def fit_best_stump(X, r, n_splits=32):
    n, d = X.shape
    best = None
    best_loss = 1e18

    for j in range(d):
        xj = X[:, j]
        thrs = np.unique(np.quantile(xj, np.linspace(0.05, 0.95, n_splits)))
        for thr in thrs:
            L = xj <= thr
            R = ~L
            if not L.any() or not R.any():
                continue
            vL = r[L].mean()
            vR = r[R].mean()
            loss = ((r[L]-vL)**2).sum() + ((r[R]-vR)**2).sum()
            if loss < best_loss:
                best_loss = loss
                best = DecisionStump(j, thr, vL, vR)
    return best


class GBDTStumpsLogLoss:
    def __init__(self, n_estimators=200, lr=0.1):
        self.n_estimators = n_estimators
        self.lr = lr
        self.init_logit = 0
        self.stumps = []

    def fit(self, X, y):
        p = max(min(y.mean(), 0.999999), 0.000001)
        self.init_logit = math.log(p/(1-p))
        F = np.full(len(y), self.init_logit)

        for _ in range(self.n_estimators):
            prob = sigmoid(F)
            r = y - prob
            stump = fit_best_stump(X, r)
            self.stumps.append(stump)
            F += self.lr * stump.predict(X)

    def predict_proba(self, X):
        F = np.full(X.shape[0], self.init_logit)
        for s in self.stumps:
            F += self.lr * s.predict(X)
        return sigmoid(F)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ---------------------- Pipeline ----------------------
def evaluate_all(y, score, label=""):
    pred = (score >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    p,r,f1,tp,fp,fn = precision_recall_f1(y, pred)
    roc = roc_auc_score_manual(y, score)
    prauc = pr_auc_score_manual(y, score)
    cm = confusion_matrix_manual(y, pred)
    return {
        "label": label,
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": float(roc),
        "pr_auc": float(prauc),
        "confusion_matrix": cm.tolist(),
    }


def load_data(train_path, test_path, target):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y_train = default_target_map(train[target])
    y_test = default_target_map(test[target]) if target in test.columns else None
    return train, test, y_train, y_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--target", default="IncidentGrade")
    args = ap.parse_args()

    log("Loading data...")
    train, test, y_train, y_test = load_data(args.train, args.test, args.target)

    log("Preprocessing...")
    pre = Preprocessor()
    X_train = pre.fit_transform(train, args.target)
    print("DEBUG: X_train shape =", X_train.shape)
    print("DEBUG: feature_names_ length =", len(pre.feature_names_))
    print("DEBUG: First 10 feature names =", pre.feature_names_[:10])
    print("DEBUG: Last 10 feature names =", pre.feature_names_[-10:])

    X_test = pre.transform(test)

    log("Training Logistic Regression...")
    lr = LogisticRegressionGD(lr=0.1, epochs=300)
    lr.fit(X_train, y_train)
    lr_tr = lr.predict_proba(X_train)
    lr_te = lr.predict_proba(X_test)

    log("Training Gradient Boosting (Stumps)...")
    gb = GBDTStumpsLogLoss(n_estimators=300, lr=0.1)
    gb.fit(X_train, y_train)
    gb_tr = gb.predict_proba(X_train)
    gb_te = gb.predict_proba(X_test)

    reports = []
    reports.append(evaluate_all(y_train, lr_tr, "LR/train"))
    reports.append(evaluate_all(y_train, gb_tr, "GB/train"))
    if y_test is not None:
        reports.append(evaluate_all(y_test, lr_te, "LR/test"))
        reports.append(evaluate_all(y_test, gb_te, "GB/test"))

    with open("metrics_report.json", "w") as f:
        json.dump(reports, f, indent=2)

    if y_test is not None:
        best = max([r for r in reports if "/test" in r["label"]], key=lambda x: (x["f1"], x["roc_auc"]))
        model = lr if best["label"].startswith("LR") else gb
        score = lr_te if best["label"].startswith("LR") else gb_te
    else:
        best = max(reports, key=lambda x: (x["f1"], x["roc_auc"]))
        model = lr if best["label"].startswith("LR") else gb
        score = lr_te if best["label"].startswith("LR") else gb_te

    preds = (score >= 0.5).astype(int)
    out = pd.DataFrame({
        "Id": test.get("Id", pd.Series(range(len(test)))),
        "proba_true_positive": score,
        "pred_label": preds
    })
    out.to_csv("predictions.csv", index=False)

    print("\n=== METRICS ===")
    for r in reports:
        print(json.dumps(r, indent=2))

    # =============================================================
    # ✅ SAVE MODELS & TRAIN DATA FOR SHAP/LIME
    # =============================================================
    import pickle
    import numpy as np

    # Save X_train and feature names
    np.save("X_train.npy", X_train)
    np.save("feature_names.npy", np.array(pre.feature_names_, dtype=object))

    # Save LR model
    try:
        with open("lr_model.pkl", "wb") as f:
            pickle.dump(lr, f)
        print("[OK] Saved lr_model.pkl")
    except Exception as e:
        print("[ERROR saving lr model]", e)

    # Save GBDT model
    try:
        with open("gbdt_model.pkl", "wb") as f:
            pickle.dump(gb, f)
        print("[OK] Saved gbdt_model.pkl")
    except Exception as e:
        print("[ERROR saving gbdt model]", e)

if __name__ == "__main__":
    main()
