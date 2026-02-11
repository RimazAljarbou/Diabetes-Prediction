import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
import streamlit as st
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------
# 1. Load and preprocess dataset
# -----------------------------
df = pd.read_csv("https://raw.githubusercontent.com/gopiashokan/dataset/main/diabetes_prediction_dataset.csv")

# Encode categorical columns
enc = OrdinalEncoder()
df["smoking_history"] = enc.fit_transform(df[["smoking_history"]])
df["gender"] = enc.fit_transform(df[["gender"]])

# Split features (X) and label (y)
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# Split into training/testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 2. Train multiple ML models
# -----------------------------
# Random Forest
rf_model = RandomForestClassifier().fit(X_train, y_train)
rf_y_pred = rf_model.predict(X_test)
rf_acc = metrics.accuracy_score(y_test, rf_y_pred)

# SVM
svm_model = SVC().fit(X_train_scaled, y_train)
svm_y_pred = svm_model.predict(X_test_scaled)
svm_acc = metrics.accuracy_score(y_test, svm_y_pred)

# Logistic Regression
lr_model = LogisticRegression().fit(X_train_scaled, y_train)
lr_y_pred = lr_model.predict(X_test_scaled)
lr_acc = metrics.accuracy_score(y_test, lr_y_pred)

# KNN
knn_model = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train)
knn_y_pred = knn_model.predict(X_test_scaled)
knn_acc = metrics.accuracy_score(y_test, knn_y_pred)

# -----------------------------
# 3. Streamlit Interface
# -----------------------------
st.set_page_config(page_title='Diabetes Prediction', page_icon='🧬')
st.markdown("<h1 style='text-align:center;'>Diabetes Prediction App</h1>", unsafe_allow_html=True)

# Show model comparison
st.markdown("### 📊 Model Accuracies")
st.write(f"**Random Forest:** {rf_acc:.2f}")
st.write(f"**SVM:** {svm_acc:.2f}")
st.write(f"**Logistic Regression:** {lr_acc:.2f}")
st.write(f"**KNN:** {knn_acc:.2f}")

# Select model
st.write("### Choose a Model for Prediction")
model_choice = st.selectbox("Model", ["Random Forest", "SVM", "Logistic Regression", "KNN"])

model_mapping = {
    "Random Forest": rf_model,
    "SVM": svm_model,
    "Logistic Regression": lr_model,
    "KNN": knn_model
}
selected_model = model_mapping[model_choice]

# -----------------------------
# 4. User input section
# -----------------------------
col1, col2 = st.columns(2, gap='large')

with col1:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    gender_dict = {'Female': 0.0, 'Male': 1.0, 'Other': 2.0}

    age = st.text_input("Age")

    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    hypertension_dict = {'No': 0, 'Yes': 1}

    heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
    heart_disease_dict = {'No': 0, 'Yes': 1}

with col2:
    smoking_history = st.selectbox("Smoking History",
                                   ["Never", "Current", "Former", "Ever", "Not Current", "No Info"])
    smoking_history_dict = {'Never': 4.0, 'No Info': 0.0, 'Current': 1.0,
                            'Former': 3.0, 'Ever': 2.0, 'Not Current': 5.0}

    bmi = st.text_input("BMI")
    hba1c_level = st.text_input("HbA1c Level")
    blood_glucose_level = st.text_input("Blood Glucose Level")

st.write("")
submit = st.button("Submit")

# -----------------------------
# 5. Prediction Output
# -----------------------------
if submit:
    try:
        user_data = np.array([[gender_dict[gender], float(age),
                               hypertension_dict[hypertension],
                               heart_disease_dict[heart_disease],
                               smoking_history_dict[smoking_history],
                               float(bmi), float(hba1c_level), float(blood_glucose_level)]])
        user_data_scaled = scaler.transform(user_data)
        test_result = selected_model.predict(user_data_scaled)

        if test_result[0] == 0:
            st.success("Diabetes Result: Negative ✅")
            st.balloons()
        else:
            st.error("Diabetes Result: Positive ⚠️ (Please consult with a doctor)")
    except ValueError:
        st.warning("⚠️ Please fill all fields correctly (numeric values required).")
