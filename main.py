

# ============================================
# SMS SPAM CLASSIFICATION USING MACHINE LEARNING
# TF-IDF + Naive Bayes + Logistic Regression + SVM
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================
# STEP 1: LOAD DATASET
# ============================================

df = pd.read_csv("spam.csv", encoding="latin1")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns)

print("\nFirst Five Rows:")
print(df.head())


# ============================================
# STEP 2: DATA PREPROCESSING
# ============================================

# Keep only useful columns
df = df[["v1", "v2"]].copy()

# Rename columns
df.columns = ["label", "message"]

# Remove missing values
df.dropna(inplace=True)

# Clean labels
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Clean message text
df["message"] = df["message"].astype(str).str.strip()

# Keep only valid labels
df = df[df["label"].isin(["ham", "spam"])]

# Remove empty messages
df = df[df["message"] != ""]

print("\nCleaned Dataset Shape:", df.shape)

print("\nSpam and Ham Distribution:")
print(df["label"].value_counts())

# Visualize dataset distribution
df["label"].value_counts().plot(
    kind="bar",
    color=["green", "red"]
)

plt.title("SMS Spam vs Legitimate Messages")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()


# ============================================
# STEP 3: SEPARATE FEATURES AND TARGET
# ============================================

X = df["message"]
y = df["label"]

print("\nInput Features:", X.shape)
print("Target Labels:", y.shape)


# ============================================
# STEP 4: TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ============================================
# STEP 5: TF-IDF VECTORIZATION
# ============================================

# TF-IDF converts text into numerical features.
# The vectorizer will be fitted separately inside each
# model pipeline using only the training messages.

# Use unigrams and bigrams
# Example: "free" and "free prize"

# ============================================
# STEP 6: CREATE ML MODELS
# ============================================

models = {
    "Naive Bayes": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                lowercase=True
            )
        ),
        (
            "classifier",
            MultinomialNB()
        )
    ]),

    "Logistic Regression": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                lowercase=True
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]),

    "Linear SVM": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                lowercase=True
            )
        ),
        (
            "classifier",
            LinearSVC()
        )
    ])
}


# ============================================
# STEP 7: TRAIN AND EVALUATE MODELS
# ============================================

results = {}

for name, model in models.items():

    print("\n================================")
    print("Training Model:", name)
    print("================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate (Ham)", "Spam"]
        )
    )


# ============================================
# STEP 8: MODEL COMPARISON GRAPH
# ============================================

plt.figure(figsize=(8, 5))

plt.bar(
    results.keys(),
    [value * 100 for value in results.values()],
    color=["orange", "blue", "green"]
)

plt.title("Comparison of Machine Learning Models")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy (%)")
plt.ylim(90, 100)

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("model_comparison.png", dpi=150)
plt.show()


# ============================================
# STEP 9: SELECT BEST MODEL
# ============================================

best_model_name = max(results, key=results.get)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

print(
    "Best Accuracy:",
    round(results[best_model_name] * 100, 2),
    "%"
)


# ============================================
# STEP 10: CONFUSION MATRIX
# ============================================

y_pred = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Spam"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("SMS Spam Classification Confusion Matrix")
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=150)
plt.show()


# ============================================
# STEP 11: SAVE TRAINED MODEL
# ============================================

joblib.dump(
    best_model,
    "sms_spam_model.pkl"
)

print("\nModel Saved Successfully!")
print("File: sms_spam_model.pkl")


# ============================================
# STEP 12: TEST CUSTOM SMS MESSAGES
# ============================================

print("\n================================")
print("SMS SPAM DETECTION SYSTEM")
print("================================")

while True:

    sms = input(
        "\nEnter SMS message (type exit to stop): "
    )

    if sms.strip().lower() == "exit":
        print("Program Stopped!")
        break

    prediction = best_model.predict([sms])[0]

    if prediction == "spam":

        print("\nPrediction: SPAM")
        print("Warning! This message may be unwanted.")

    else:

        print("\nPrediction: LEGITIMATE")
        print("This message appears to be normal.")
