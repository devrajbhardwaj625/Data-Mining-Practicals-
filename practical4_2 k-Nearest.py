# Practical 4.2 :
# Use K-nearest classification algorithms to build classifiers on any two datasets. Pre-process the datasets. Compare the Accuracy, Precision, Recall and F1 measure reported for each dataset under the following situations:
# i. Using Holdout method (Random sampling):
# a) Training set = 80% Test set = 20%
# b) Training set = 66.6% (2/3rd of total), Test set = 33.3%
# ii. Using Cross-Validation:
# a) 10-fold
# b) 5-fold

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load two datasets
breast_cancer = load_breast_cancer()
iris = load_iris()

datasets = [
    ("Breast Cancer Dataset", breast_cancer.data, breast_cancer.target),
    ("Iris Dataset", iris.data, iris.target)
]

# Scoring metrics for Cross-Validation
model_scoring = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted"
}

# Function to create KNN model with preprocessing
def create_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])

# Perform experiments on both datasets
for dataset_name, X, y in datasets:

    print("\n==============================================")
    print(dataset_name)
    print("==============================================")

    # i) Using Holdout Method (Random Sampling)

    # a) Training = 80%, Testing = 20%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.80, random_state=42, stratify=y
    )

    knn = create_model()
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\nHoldout Method - 80:20")
    print("----------------------------------------------")
    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))
    print("Accuracy  :", round(accuracy * 100, 2), "%")
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall    :", round(recall * 100, 2), "%")
    print("F1-score  :", round(f1 * 100, 2), "%")

    # b) Training = 66.6%, Testing = 33.3%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.666, random_state=42, stratify=y
    )

    knn = create_model()
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\nHoldout Method - 66.6:33.3")
    print("----------------------------------------------")
    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))
    print("Accuracy  :", round(accuracy * 100, 2), "%")
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall    :", round(recall * 100, 2), "%")
    print("F1-score  :", round(f1 * 100, 2), "%")

    # ii) Using Cross-Validation

    # a) 10-Fold Cross-Validation
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    knn = create_model()
    cv_results = cross_validate(
        knn, X, y, cv=cv, scoring=model_scoring
    )

    print("\n10-Fold Cross-Validation")
    print("----------------------------------------------")
    print("Accuracy  :", round(cv_results["test_accuracy"].mean() * 100, 2), "%")
    print("Precision :", round(cv_results["test_precision"].mean() * 100, 2), "%")
    print("Recall    :", round(cv_results["test_recall"].mean() * 100, 2), "%")
    print("F1-score  :", round(cv_results["test_f1"].mean() * 100, 2), "%")

    # b) 5-Fold Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    knn = create_model()
    cv_results = cross_validate(
        knn, X, y, cv=cv, scoring=model_scoring
    )

    print("\n5-Fold Cross-Validation")
    print("----------------------------------------------")
    print("Accuracy  :", round(cv_results["test_accuracy"].mean() * 100, 2), "%")
    print("Precision :", round(cv_results["test_precision"].mean() * 100, 2), "%")
    print("Recall    :", round(cv_results["test_recall"].mean() * 100, 2), "%")
    print("F1-score  :", round(cv_results["test_f1"].mean() * 100, 2), "%")
