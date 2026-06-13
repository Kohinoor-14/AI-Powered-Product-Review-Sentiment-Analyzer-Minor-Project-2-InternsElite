import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# LOAD DATASET
# ==========================

print("Loading Dataset...")

df = pd.read_csv("data/IMDB Dataset.csv")

X = df["review"]
y = df["sentiment"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# TF-IDF
# ==========================

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================
# LOGISTIC REGRESSION
# ==========================

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_tfidf, y_train)

lr_predictions = lr_model.predict(X_test_tfidf)

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

print("\n==========================")
print("LOGISTIC REGRESSION")
print("==========================")

print(f"Accuracy: {lr_accuracy * 100:.2f}%")

print(
    classification_report(
        y_test,
        lr_predictions
    )
)

# ==========================
# CONFUSION MATRIX
# ==========================

cm = confusion_matrix(
    y_test,
    lr_predictions
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/logistic_confusion_matrix.png")
plt.close()

# ==========================
# NAIVE BAYES
# ==========================

print("\nTraining Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(
    X_train_tfidf,
    y_train
)

nb_predictions = nb_model.predict(
    X_test_tfidf
)

nb_accuracy = accuracy_score(
    y_test,
    nb_predictions
)

print("\n==========================")
print("NAIVE BAYES")
print("==========================")

print(f"Accuracy: {nb_accuracy * 100:.2f}%")

print(
    classification_report(
        y_test,
        nb_predictions
    )
)

# ==========================
# MODEL COMPARISON
# ==========================

models = [
    "Logistic Regression",
    "Naive Bayes"
]

accuracies = [
    lr_accuracy * 100,
    nb_accuracy * 100
]

plt.figure(figsize=(8, 5))

plt.bar(
    models,
    accuracies
)

plt.ylabel("Accuracy (%)")
plt.title("Model Comparison")

plt.savefig(
    "outputs/model_comparison.png"
)

plt.close()

# ==========================
# SAVE BEST MODEL
# ==========================

if lr_accuracy > nb_accuracy:

    best_model = lr_model
    best_name = "Logistic Regression"

else:

    best_model = nb_model
    best_name = "Naive Bayes"

with open(
    "models/best_model.pkl",
    "wb"
) as file:

    pickle.dump(
        best_model,
        file
    )

with open(
    "models/tfidf_vectorizer.pkl",
    "wb"
) as file:

    pickle.dump(
        vectorizer,
        file
    )

print(
    f"\nBest Model Saved: {best_name}"
)

print(
    "\nFiles Created:"
)

print(
    "outputs/logistic_confusion_matrix.png"
)

print(
    "outputs/model_comparison.png"
)

print(
    "models/best_model.pkl"
)