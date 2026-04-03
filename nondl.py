# ============================================================
# 1. IMPORTS
# ============================================================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ============================================================
# 2. LOAD DATA
# ============================================================
df = pd.read_csv(r"C:\Users\ASUS\OneDrive\Desktop\datasets\datasets\newd.csv")  # change path

print(df.head())
print(df.info())

# ============================================================
# 3. BASIC CLEANING
# ============================================================
df.dropna(inplace=True)

# Optional: lowercase
df['text'] = df['text'].str.lower()

# ============================================================
# 4. ENCODE CATEGORY (multi-class)
# ============================================================
le = LabelEncoder()
df['category_encoded'] = le.fit_transform(df['category'])

print("Category mapping:")
for i, label in enumerate(le.classes_):
    print(i, "->", label)

# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================
X_train, X_test, y_train_bin, y_test_bin = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

_, _, y_train_cat, y_test_cat = train_test_split(
    df['text'], df['category_encoded'], test_size=0.2, random_state=42
)

# ============================================================
# 6. TF-IDF VECTORIZATION
# ============================================================
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ============================================================
# 7. MODEL 1: LOGISTIC REGRESSION (BEST BASELINE)
# ============================================================

# Binary classification
lr_bin = LogisticRegression(max_iter=1000)
lr_bin.fit(X_train_vec, y_train_bin)

y_pred_bin = lr_bin.predict(X_test_vec)

print("\n=== Logistic Regression (Binary) ===")
print("Accuracy:", accuracy_score(y_test_bin, y_pred_bin))
print(classification_report(y_test_bin, y_pred_bin))


# Multi-class classification
lr_cat = LogisticRegression(max_iter=1000)
lr_cat.fit(X_train_vec, y_train_cat)

y_pred_cat = lr_cat.predict(X_test_vec)

print("\n=== Logistic Regression (Category) ===")
print("Accuracy:", accuracy_score(y_test_cat, y_pred_cat))
print(classification_report(y_test_cat, y_pred_cat, target_names=le.classes_))

# ============================================================
# 8. MODEL 2: RANDOM FOREST (OPTIONAL)
# ============================================================

rf_bin = RandomForestClassifier(n_estimators=100)
rf_bin.fit(X_train_vec, y_train_bin)

y_pred_rf = rf_bin.predict(X_test_vec)

print("\n=== Random Forest (Binary) ===")
print("Accuracy:", accuracy_score(y_test_bin, y_pred_rf))
print(classification_report(y_test_bin, y_pred_rf))

# ============================================================
# 9. SAVE MODEL (IMPORTANT)
# ============================================================
import joblib

joblib.dump(lr_bin, "binary_model.pkl")
joblib.dump(lr_cat, "category_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(le, "label_encoder.pkl")

print("✅ Models saved successfully!")