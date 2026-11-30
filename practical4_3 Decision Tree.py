# Practical 4.3 : 
# Use Decision tree classification algorithms to build classifiers on any two datasets. Pre-process the datasets. Compare the Accuracy, Precision, Recall and F1 measure reported for each dataset under the following situations:
# i. Using Holdout method (Random sampling):
# a) Training set = 80% Test set = 20%
# b) Training set = 66.6% (2/3rd of total), Test set = 33.3%
# ii. Using Cross-Validation:
# a) 10-fold
# b) 5-fold

import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load two datasets
iris = load_iris()
breast_cancer = load_breast_cancer()

datasets = [
    ("Iris Dataset", iris.data, iris.target),
    ("Breast Cancer Dataset", breast_cancer.data, breast_cancer.target)
]

# Function to create Decision Tree model
def create_model():
    return DecisionTreeClassifier(random_state=42)

# Scoring metrics for Cross-Validation
model_scoring = [
    "accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted"
]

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

    model = create_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    fmeasure = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\nHoldout Method - 80:20")
    print("----------------------------------------------")
    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))
    print("Accuracy  :", round(accuracy * 100, 2), "%")
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall    :", round(recall * 100, 2), "%")
    print("F1-score  :", round(fmeasure * 100, 2), "%")

    # b) Training = 66.6%, Testing = 33.3%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.666, random_state=42, stratify=y
    )

    model = create_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    fmeasure = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\nHoldout Method - 66.6:33.3")
    print("----------------------------------------------")
    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))
    print("Accuracy  :", round(accuracy * 100, 2), "%")
    print("Precision :", round(precision * 100, 2), "%")
    print("Recall    :", round(recall * 100, 2), "%")
    print("F1-score  :", round(fmeasure * 100, 2), "%")

    # ii) Using Cross-Validation

    # a) 10-Fold Cross-Validation
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    model = create_model()
    scores = cross_validate(
        model, X, y, cv=cv, scoring=model_scoring
    )

    print("\n10-Fold Cross-Validation")
    print("----------------------------------------------")
    print("Accuracy  :", round(scores["test_accuracy"].mean() * 100, 2), "%")
    print("Precision :", round(scores["test_precision_weighted"].mean() * 100, 2), "%")
    print("Recall    :", round(scores["test_recall_weighted"].mean() * 100, 2), "%")
    print("F1-score  :", round(scores["test_f1_weighted"].mean() * 100, 2), "%")

    # b) 5-Fold Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = create_model()
    scores = cross_validate(
        model, X, y, cv=cv, scoring=model_scoring
    )

    print("\n5-Fold Cross-Validation")
    print("----------------------------------------------")
    print("Accuracy  :", round(scores["test_accuracy"].mean() * 100, 2), "%")
    print("Precision :", round(scores["test_precision_weighted"].mean() * 100, 2), "%")
    print("Recall    :", round(scores["test_recall_weighted"].mean() * 100, 2), "%")
    print("F1-score  :", round(scores["test_f1_weighted"].mean() * 100, 2), "%")
