import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Student Pass/Fail Predictor", layout="wide")
st.title("Student Pass / Fail Classifier")
st.write("Study hours, attendance, aur previous marks ki madad se Random Forest prediction.")


@st.cache_data
def load_data(n_samples: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    study_hours = np.round(rng.uniform(0.5, 8.0, n_samples), 1)
    attendance = np.round(rng.uniform(40.0, 100.0, n_samples), 1)
    prev_marks = np.round(rng.uniform(25.0, 98.0, n_samples), 1)

    latent_score = (
        0.55 * prev_marks
        + 0.25 * attendance
        + 3.2 * study_hours
        + rng.normal(0, 6.0, n_samples)
    )
    passed = (latent_score >= 68.0).astype(int)

    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "prev_marks": prev_marks,
        "passed": passed,
    })


@st.cache_resource
def train_model(df: pd.DataFrame):
    features = ["study_hours", "attendance", "prev_marks"]
    X = df[features]
    y = df["passed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
        )),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }
    cm = confusion_matrix(y_test, y_pred)
    importances = pd.Series(
        model.named_steps["rf"].feature_importances_,
        index=features,
    ).sort_values(ascending=False)
    return model, metrics, cm, importances


df = load_data()
model, metrics, cm, importances = train_model(df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
col2.metric("Precision", f"{metrics['precision']:.2%}")
col3.metric("Recall", f"{metrics['recall']:.2%}")
col4.metric("F1-Score", f"{metrics['f1']:.2%}")

st.sidebar.header("New Student Input")
study_hours = st.sidebar.slider("Study Hours / Day", 0.0, 10.0, 4.5, 0.5)
attendance = st.sidebar.slider("Attendance (%)", 0.0, 100.0, 82.0, 1.0)
prev_marks = st.sidebar.slider("Previous Exam Marks", 0.0, 100.0, 71.0, 1.0)

student_df = pd.DataFrame([{
    "study_hours": study_hours,
    "attendance": attendance,
    "prev_marks": prev_marks,
}])
pred = model.predict(student_df)[0]
prob = model.predict_proba(student_df)[0, 1]

st.subheader("Prediction Result")
label = "Pass" if pred == 1 else "Fail"
st.success(f"Predicted Result: **{label}** (Pass Probability: {prob:.1%})" if pred == 1 else f"Predicted Result: **{label}** (Pass Probability: {prob:.1%})")

left, right = st.columns(2)
with left:
    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"]).plot(ax=ax, cmap="Blues")
    st.pyplot(fig)

with right:
    st.subheader("Feature Importance")
    st.bar_chart(importances)
