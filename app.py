import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Fraud Detection App")
st.title("Fraud Prediction (Isolation Forest)")
st.write("Upload a transaction dataset to predict which transactions are likely fraud (unsupervised anomaly detection).")


uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is None:
    st.info("Please upload a CSV file to continue.")
    st.stop()

# Load dataset
raw = pd.read_csv(uploaded_file)
st.subheader("Original Dataset")
st.dataframe(raw.head())

label_col = "Fraudulent" if "Fraudulent" in raw.columns else None

# Drop identifiers typically not useful for anomaly detection
drop_cols = [c for c in ["Transaction_ID", "User_ID"] if c in raw.columns]
feature_df = raw.drop(columns=drop_cols, errors="ignore")

# Drop the label from features if present
if label_col and label_col in feature_df.columns:
    feature_df = feature_df.drop(columns=[label_col], errors="ignore")

# Convert potentially numeric strings to numeric
# (helps when blanks exist)
for c in feature_df.columns:
    if c == "Transaction_Type":
        continue

# Identify numeric/categorical columns
numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

# Coerce numeric columns (if they are object due to blanks)
for c in numeric_cols:
    feature_df[c] = pd.to_numeric(feature_df[c], errors="coerce")

# Recompute after coercion
numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ]
)

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ],
    remainder="drop",
)

st.subheader("Isolation Forest Settings")
contamination = st.slider("Estimated fraction of anomalies", 0.01, 0.2, 0.05, 0.01)
n_estimators = st.slider("Number of trees", 100, 1000, 400, 50)

model = IsolationForest(
    n_estimators=n_estimators,
    contamination=contamination,
    random_state=42,
    n_jobs=-1,
)

pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])

# Fit
pipe.fit(feature_df)

# Transform features once for scoring
X_trans = pipe.named_steps["preprocess"].transform(feature_df)

pred = pipe.named_steps["model"].predict(X_trans)
# 1 -> inlier, -1 -> outlier
is_anomaly = (pred == -1).astype(int)

# decision_function: higher = more normal; invert for anomaly_score (higher = more anomalous)
scores_normality = pipe.named_steps["model"].decision_function(X_trans)
anomaly_score = -scores_normality

results = raw.copy()
results["is_anomaly"] = is_anomaly
results["anomaly_score"] = anomaly_score

st.subheader("Results: Flagged Anomalies")
st.write(f"Predicted fraud transactions (flagged anomalies): {int(results['is_anomaly'].sum())}")

cols_to_show = [
    c
    for c in [
        "Transaction_ID",
        "User_ID",
        "Transaction_Amount",
        "Transaction_Type",
        "Time_of_Transaction",
        "Device_Used",
        "Location",
        "Payment_Method",
        "anomaly_score",
        "is_anomaly",
        label_col,
    ]
    if c in results.columns
]

st.dataframe(results[cols_to_show].head(20))

# Plot anomaly score distribution
st.subheader("Anomaly Score Distribution")
plt.figure(figsize=(8, 4))
plt.hist(results["anomaly_score"], bins=50, color="steelblue", alpha=0.9)
plt.title("Anomaly score distribution (higher = more anomalous)")
plt.xlabel("anomaly_score")
plt.ylabel("count")
plt.tight_layout()
st.pyplot(plt.gcf())
plt.close()

# Top suspicious
st.subheader("Top Suspicious Transactions")
top_k = st.slider("How many top transactions to show", 5, 200, 25, 5)
top = results.sort_values("anomaly_score", ascending=False).head(top_k)
st.dataframe(top[cols_to_show])

# Optional evaluation vs Fraudulent label (unsupervised model)
if label_col:
    from sklearn.metrics import classification_report, confusion_matrix

    st.subheader("Optional: Evaluation vs Fraudulent (if present)")
    y_true = results[label_col].astype(int).values
    y_hat = results["is_anomaly"].values

    st.write("Confusion matrix (anomalies considered positive):")
    st.write(confusion_matrix(y_true, y_hat))

    st.write("Classification report:")
    st.text(classification_report(y_true, y_hat, digits=4))

# Download results
csv = results.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Anomaly Scored Dataset",
    data=csv,
    file_name="anomaly_scored_dataset.csv",
    mime="text/csv",
)

