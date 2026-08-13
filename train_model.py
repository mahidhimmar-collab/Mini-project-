import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("C:\\Users\\mahid\\OneDrive\\Desktop\\Smart_Crop_Recommendation\\Crop_recommendation.csv")


# ---------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# ---------------------------------------------------
# 3. FEATURES AND TARGET
# ---------------------------------------------------

X = df[
    [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall"
    ]
]

y = df["label"]

# ---------------------------------------------------
# 4. LABEL ENCODING
# ---------------------------------------------------

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ---------------------------------------------------
# 5. TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

# ---------------------------------------------------
# 6. FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# 7. DECISION TREE
# ---------------------------------------------------

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(
    y_test,
    dt_pred,
    average="weighted",
    zero_division=0
)
dt_recall = recall_score(
    y_test,
    dt_pred,
    average="weighted",
    zero_division=0
)
dt_f1 = f1_score(
    y_test,
    dt_pred,
    average="weighted",
    zero_division=0
)

print("\n========== DECISION TREE ==========")
print("Accuracy :", dt_accuracy)
print("Precision:", dt_precision)
print("Recall   :", dt_recall)
print("F1 Score :", dt_f1)

# ---------------------------------------------------
# 8. SVM
# ---------------------------------------------------

svm_model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

svm_model.fit(X_train_scaled, y_train)

svm_pred = svm_model.predict(X_test_scaled)

svm_accuracy = accuracy_score(y_test, svm_pred)
svm_precision = precision_score(
    y_test,
    svm_pred,
    average="weighted",
    zero_division=0
)
svm_recall = recall_score(
    y_test,
    svm_pred,
    average="weighted",
    zero_division=0
)
svm_f1 = f1_score(
    y_test,
    svm_pred,
    average="weighted",
    zero_division=0
)

print("\n========== SVM ==========")
print("Accuracy :", svm_accuracy)
print("Precision:", svm_precision)
print("Recall   :", svm_recall)
print("F1 Score :", svm_f1)

# ---------------------------------------------------
# 9. CLASSIFICATION REPORT
# ---------------------------------------------------

print("\n========== SVM CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        svm_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# ---------------------------------------------------
# 10. CONFUSION MATRIX
# ---------------------------------------------------

cm = confusion_matrix(y_test, svm_pred)

print("\nConfusion Matrix:")
print(cm)

# ---------------------------------------------------
# 11. SAVE MODELS
# ---------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(dt_model, "models/decision_tree.pkl")
joblib.dump(svm_model, "models/svm.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("\nModels saved successfully!")

# ---------------------------------------------------
# 12. MODEL COMPARISON
# ---------------------------------------------------

results = pd.DataFrame({
    "Model": ["Decision Tree", "SVM"],
    "Accuracy": [dt_accuracy, svm_accuracy],
    "Precision": [dt_precision, svm_precision],
    "Recall": [dt_recall, svm_recall],
    "F1 Score": [dt_f1, svm_f1]
})

print("\n========== MODEL COMPARISON ==========")
print(results)
