# ============================================================
# 1. IMPORTS
# ============================================================
import joblib

# ============================================================
# 2. LOAD ALL MODELS
# ============================================================
lr_binary = joblib.load("binary_model.pkl")
lr_category = joblib.load("category_model.pkl")

# Optional (only if saved)
try:
    rf_model = joblib.load("rf_model.pkl")
    rf_available = True
except:
    rf_available = False

vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

print("✅ All models loaded!")

# ============================================================
# 3. PREDICTION FUNCTION (ALL MODELS)
# ============================================================
def predict_all(text):
    text_clean = text.lower()
    text_vec = vectorizer.transform([text_clean])
    
    results = {}
    
    # Logistic Regression (Binary)
    lr_bin_pred = lr_binary.predict(text_vec)[0]
    lr_bin_prob = lr_binary.predict_proba(text_vec)[0][1]
    
    # Logistic Regression (Category)
    lr_cat_pred = lr_category.predict(text_vec)[0]
    lr_cat_name = label_encoder.inverse_transform([lr_cat_pred])[0]
    
    results["Logistic Regression"] = {
        "malicious": int(lr_bin_pred),
        "confidence": round(lr_bin_prob, 3),
        "category": lr_cat_name
    }
    
    # Random Forest (if exists)
    if rf_available:
        rf_pred = rf_model.predict(text_vec)[0]
        
        results["Random Forest"] = {
            "malicious": int(rf_pred)
        }
    
    return results

# ============================================================
# 4. INTERACTIVE TESTING
# ============================================================
while True:
    user_input = input("\nEnter prompt (or 'exit'): ")
    
    if user_input.lower() == "exit":
        break
    
    output = predict_all(user_input)
    
    print("\n🔍 MODEL COMPARISON:")
    for model_name, result in output.items():
        print(f"\n--- {model_name} ---")
        for k, v in result.items():
            print(f"{k}: {v}")