import streamlit as st
import subprocess
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
# streamlit_app.py
from compare_boosters1 import LogisticRegressionGD, GBDTStumpsLogLoss
import pickle

# NEW LIBRARIES
import shap
from lime.lime_tabular import LimeTabularExplainer

# ===============================
# Streamlit Page Config
# ===============================
st.set_page_config(
    page_title="Security Incident Booster Dashboard",
    layout="wide",
    page_icon="🔐"
)

st.title("🔐 Microsoft Security Incident Prediction Dashboard")
st.write("---")


# ===============================
# RUN compare_boosters1.py
# ===============================
st.header("⚙️ Step 1 — Run Model Training")

col1, col2 = st.columns(2)
with col1:
    train_file = st.text_input("Train CSV Path", "train.csv")
with col2:
    test_file = st.text_input("Test CSV Path", "test.csv")

run_button = st.button("🚀 Run compare_boosters1.py")

if run_button:
    with st.spinner("Running training script..."):
        try:
            subprocess.run(
                ["python", "compare_boosters1.py", "--train", train_file, "--test", test_file],
                check=True
            )
            st.success("✅ compare_boosters1.py executed successfully!")
        except Exception as e:
            st.error(f"❌ Error while running script:\n{e}")


st.write("---")
st.header("📊 Step 2 — Evaluation Metrics")


# ===============================
# LOAD metrics_report.json
# ===============================
try:
    with open("metrics_report.json", "r") as f:
        metrics = json.load(f)
    st.success("✅ metrics_report.json loaded!")
except:
    st.warning("⚠️ metrics_report.json not found. Run the script first!")
    st.stop()


# Display metrics
st.subheader("📄 Raw Metrics Data")
st.json(metrics)


# ===============================
# FIND THE BEST MODEL
# ===============================
st.header("🏆 Best Algorithm")

def best_model(metrics):
    candidates = []
    for m in metrics:
        candidates.append((m["f1"], m["roc_auc"], m["label"]))
    candidates.sort(reverse=True, key=lambda x: (x[0], x[1]))
    return candidates[0]

best_f1, best_roc, best_label = best_model(metrics)

best_model_name = best_label.split("/")[0]  # LR or GB
best_split = best_label.split("/")[1]

st.success(f"✅ **Best Algorithm: {best_model_name}**")
st.info(f"Dataset used: **{best_split}**")
st.metric("Best F1 Score", f"{best_f1:.4f}")
st.metric("Best ROC-AUC", f"{best_roc:.4f}")

st.write("---")


# ===============================
# LOAD predictions.csv
# ===============================
st.header("📁 Step 3 — Predictions")

try:
    preds_df = pd.read_csv("predictions.csv")
    st.success("✅ predictions.csv loaded!")
    st.write(preds_df.head())
except:
    st.warning("⚠️ predictions.csv not found.")
    st.stop()


# ===============================
# Load true labels
# ===============================
try:
    test_df = pd.read_csv(test_file)
    y_true = (test_df["IncidentGrade"].astype(str).str.lower() == "truepositive").astype(int)
    y_score = preds_df["proba_true_positive"].values
    y_pred = preds_df["pred_label"].values
    labels_available = True
except:
    labels_available = False


st.write("---")
st.header("📈 Step 4 — Visualizations")


# ===============================
# ROC Curve
# ===============================
if labels_available:
    st.subheader("📈 ROC Curve")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr)
    st.pyplot(fig)


# ===============================
# PR Curve
# ===============================
if labels_available:
    st.subheader("📉 Precision–Recall Curve")
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots()
    ax.plot(recall, precision)
    st.pyplot(fig)


# ===============================
# Confusion Matrix
# ===============================
if labels_available:
    st.subheader("🧮 Confusion Matrix")
    st.write(confusion_matrix(y_true, y_pred))


# ===============================
# HISTOGRAM
# ===============================
st.subheader("📊 Histogram")
fig, ax = plt.subplots()
ax.hist(preds_df["proba_true_positive"], bins=30)
st.pyplot(fig)


# ===============================
# ✅ SHAP + LIME EXPLAINABILITY (WITH TEXTUAL XAI)
# ===============================
st.write("---")
st.header("🧠 Step 5 — Explainability (SHAP + LIME)")

st.info("Loading model + feature matrix from compare_boosters1.py...")

# Load training matrix
try:
    Xtrain = np.load("X_train.npy")
    feature_names = np.load("feature_names.npy", allow_pickle=True)
except:
    st.error("❌ Missing X_train.npy or feature_names.npy.")
    st.stop()

# ✅ ✅ ✅ FIXED MODEL LOADING ✅ ✅ ✅
try:
    import pickle

    if best_model_name.upper() == "LR":
        model = pickle.load(open("lr_model.pkl", "rb"))
    elif best_model_name.upper() == "GB":
        model = pickle.load(open("gbdt_model.pkl", "rb"))
    else:
        st.error(f"Unknown model: {best_model_name}")
        st.stop()

except Exception as e:
    st.error(f"❌ Model pickle not found: {e}")
    st.stop()

# For SHAP: return a 1D vector (positive-class prob)
def model_predict_shap(X):
    # Both LR and GB in your code return 1D prob of class 1
    return model.predict_proba(X)  # shape: (n_samples,)

# For LIME: return a 2D matrix (prob_0, prob_1)
def model_predict_lime(X):
    p1 = model.predict_proba(X)          # shape: (n_samples,)
    p0 = 1.0 - p1
    return np.column_stack([p0, p1])     # shape: (n_samples, 2)

# ===============================
# SAMPLE
# ===============================
sample_idx = st.number_input("Select a sample index:", 0, len(Xtrain)-1, 0)
instance = Xtrain[sample_idx:sample_idx+1]

st.write(f"🔍 Explaining sample **{sample_idx}**")





# ===============================
# SHAP
# ===============================
st.subheader("🔥 SHAP Explainability")

# Small background sample for KernelExplainer
background = Xtrain[:50]
explainer = shap.KernelExplainer(model_predict_shap, background)

# Explain the single chosen instance
shap_values = explainer.shap_values(instance)  # returns (1, n_features) or 1D

# Normalize to 1D
shap_row = np.asarray(shap_values).reshape(-1)

# Validate lengths
if len(shap_row) != len(feature_names):
    st.error(f"❌ SHAP mismatch: {len(shap_row)} values vs {len(feature_names)} features")
    st.stop()

# Top 10 features
top_ids = np.argsort(np.abs(shap_row))[::-1][:10]

xai_text = "### 📝 SHAP Text Explanation\n\n"
for i in top_ids:
    val = float(shap_row[i])
    direction = "increased" if val > 0 else "decreased"
    xai_text += f"- **{feature_names[i]}** {direction} probability by **{abs(val):.4f}**\n"

st.markdown(xai_text)


# ===============================
# LIME
# ===============================
st.subheader("🌿 LIME Explainability")

lime_explainer = LimeTabularExplainer(
    Xtrain,
    feature_names=list(feature_names),
    class_names=["Not TP", "TruePositive"],
    discretize_continuous=True
)

exp = lime_explainer.explain_instance(
    Xtrain[sample_idx],
    model_predict_lime,        # <-- use the 2D proba function here
    num_features=10
)

st.write(exp.as_list())

lime_text = "### 📝 LIME Text Explanation\n\n"
for feat, val in exp.as_list():
    lime_text += f"- **{feat}** with weight **{val:.4f}**\n"
st.markdown(lime_text)
