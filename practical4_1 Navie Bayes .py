# Practical 4.1 : 
# Use Naive bayes classification algorithms to build classifiers on any two datasets. Pre-process the datasets. Compare the Accuracy, Precision, Recall and F1 measure reported for each dataset under the following situations:
# i. Using Holdout method (Random sampling):
# a) Training set = 80% Test set = 20%
# b) Training set = 66.6% (2/3rd of total), Test set = 33.3%
# ii. Using Cross-Validation:
# a) 10-fold
# b) 5-fold

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

wine = load_wine()
print("\nData  :", wine.data)
print("\nTarget  :", wine.target)
print("\nFeatures  :", wine.feature_names)
print("\nTarget Names  :", wine.target_names)

x = wine.data
y = wine.target

# i) Using Holdout method (Random sampling):
# a) Training set = 80%, Test set = 20%
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.80, random_state=42, stratify=y
)
model = GaussianNB()

model.fit(x_train, y_train)
y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print("\nWine Dataset - Naive Bayes - Holdout 80:20")
print("-----------------------------------------------------")
print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall :", round(recall * 100, 2), "%")
print("F1-score :", round(f1 * 100, 2), "%")

# b) Training set = 66.6%, Test set = 33.3%
x_train2, x_test2, y_train2, y_test2 = train_test_split(
    x, y, train_size=0.666, random_state=42, stratify=y
)
model.fit(x_train2, y_train2)
y_pred2 = model.predict(x_test2)
accuracy = accuracy_score(y_test2, y_pred2)
precision = precision_score(y_test2, y_pred2, average="weighted", zero_division=0)
recall = recall_score(y_test2, y_pred2, average="weighted", zero_division=0)
f1 = f1_score(y_test2, y_pred2, average="weighted", zero_division=0)

print("\nWine Dataset - Naive Bayes - Holdout 66.6:33.3")
print("-----------------------------------------------------")
print("Training samples:", len(x_train2))
print("Testing samples:", len(x_test2))
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall :", round(recall * 100, 2), "%")
print("F1-score :", round(f1 * 100, 2), "%")

# ii) Using Cross-Validation:
WineX = wine.data
Winey = wine.target

model_scoring = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted",
}

# a) 10-Fold Cross Validation
crossval = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
model = GaussianNB()
scores = cross_validate(
    estimator=model, X=WineX, y=Winey, cv=crossval, scoring=model_scoring
)

accuracy = scores["test_accuracy"].mean()
precision = scores["test_precision"].mean()
recall = scores["test_recall"].mean()
f1 = scores["test_f1"].mean()

print("\nWine Dataset - Naive Bayes - 10-Fold Cross Validation")
print("-----------------------------------------------------")
print("Accuracy  :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall    :", round(recall * 100, 2), "%")
print("F1-score  :", round(f1 * 100, 2), "%")

# b) 5-Fold Cross Validation
crossval = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = GaussianNB()
scores = cross_validate(
    estimator=model, X=WineX, y=Winey, cv=crossval, scoring=model_scoring
)

accuracy = scores["test_accuracy"].mean()
precision = scores["test_precision"].mean()
recall = scores["test_recall"].mean()
f1 = scores["test_f1"].mean()

print("\nWine Dataset - Naive Bayes - 5-Fold Cross Validation")
print("------------------------------------------------------")
print("Accuracy  :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall    :", round(recall * 100, 2), "%")
print("F1-score  :", round(f1 * 100, 2), "%")
