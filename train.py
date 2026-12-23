import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp_core import preprocess

LABELS = ["Negative", "Neutral", "Positive"]

df = pd.read_csv(sys.argv[1]).dropna(subset=["Review"])
df["label"] = df["Ratings"].map({1: "Negative", 2: "Negative", 3: "Neutral",
                                 4: "Positive", 5: "Positive"})
df["clean"] = df["Review"].map(preprocess)
df = df[df["clean"] != ""]
df = df.groupby("clean")["label"].agg(lambda s: s.mode().iat[0]).reset_index()
print("Unique reviews:", len(df))
print(df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

models = {
    "Majority baseline": DummyClassifier(),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(C=0.3, class_weight="balanced"),
    "Logistic Regression": LogisticRegression(C=2, max_iter=2000, class_weight="balanced"),
}
results, fitted = {}, {}
for name, clf in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                               max_features=40000, sublinear_tf=True)),
                     ("clf", clf)]).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {"accuracy": accuracy_score(y_test, pred),
                     "macro_f1": f1_score(y_test, pred, average="macro")}
    fitted[name] = pipe
    print(name, {k: round(v, 3) for k, v in results[name].items()})
final = fitted["Linear SVM"]
pred = final.predict(X_test)
report = classification_report(y_test, pred, labels=LABELS, digits=3)
print(report)

ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=LABELS, cmap="Blues")
plt.title("Linear SVM confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

joblib.dump(final, "model.joblib", compress=3)
with open("metrics.json", "w") as f:
    json.dump({"comparison": results, "report": report}, f, indent=2)
