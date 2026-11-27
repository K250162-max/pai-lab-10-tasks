
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer()

X = data.data
y = data.target

print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


def confusion(y_true, y_pred):
    TP = 0
    TN = 0
    FP = 0
    FN = 0

    for i in range(len(y_true)):
        if y_true[i] == 1 and y_pred[i] == 1:
            TP += 1
        elif y_true[i] == 0 and y_pred[i] == 0:
            TN += 1
        elif y_true[i] == 0 and y_pred[i] == 1:
            FP += 1
        elif y_true[i] == 1 and y_pred[i] == 0:
            FN += 1

    return TP, TN, FP, FN


def precision(TP, FP):
    return TP / (TP + FP)


def recall(TP, FN):
    return TP / (TP + FN)


def f1(precision_value, recall_value):
    return 2 * (precision_value * recall_value) / (precision_value + recall_value)


TP, TN, FP, FN = confusion(y_test, y_pred)

p = precision(TP, FP)
r = recall(TP, FN)
f = f1(p, r)

accuracy = (TP + TN) / (TP + TN + FP + FN)

print("\nManual Evaluation:")
print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

print("\nAccuracy:", accuracy)
print("Precision:", p)
print("Recall:", r)
print("F1 Score:", f)

print("\nConfusion Matrix using Sklearn:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report using Sklearn:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
