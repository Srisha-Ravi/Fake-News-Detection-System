"""
Diagnostic script to check your model status and test predictions
"""
import joblib
import os
import re
import numpy as np
from datetime import datetime

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

print("\n" + "="*70)
print("FAKE NEWS MODEL DIAGNOSTIC")
print("="*70)

# Check if files exist
print("\n1. Checking model files...")
if os.path.exists(MODEL_PATH):
    mod_time = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))
    print(f"   ✓ Model found: {MODEL_PATH}")
    print(f"   📅 Last modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
else:
    print(f"   ❌ Model NOT found: {MODEL_PATH}")
    print("   → You need to run: python src/train_model.py")
    exit(1)

if os.path.exists(VECTORIZER_PATH):
    vec_time = datetime.fromtimestamp(os.path.getmtime(VECTORIZER_PATH))
    print(f"   ✓ Vectorizer found: {VECTORIZER_PATH}")
    print(f"   📅 Last modified: {vec_time.strftime('%Y-%m-%d %H:%M:%S')}")
else:
    print(f"   ❌ Vectorizer NOT found: {VECTORIZER_PATH}")
    exit(1)

# Load model
print("\n2. Loading model...")
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("   ✓ Model and vectorizer loaded successfully")
except Exception as e:
    print(f"   ❌ Error loading model: {e}")
    exit(1)

# Check model type
print("\n3. Checking model type...")
print(f"   Model class: {type(model).__name__}")
print(f"   Has predict_proba: {hasattr(model, 'predict_proba')}")

if hasattr(model, 'predict_proba'):
    print("   ✅ Model is CALIBRATED (new version)")
else:
    print("   ⚠️  Model is NOT calibrated (old version)")
    print("   → Please retrain with: python src/train_model.py")

# Check vectorizer
print("\n4. Checking vectorizer...")
print(f"   Max features: {vectorizer.max_features}")
print(f"   N-gram range: {vectorizer.ngram_range}")
print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")

# Test function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def test_prediction(title, text, expected):
    article = f"{title} {text}"
    cleaned = clean_text(article)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(vec)[0]
        confidence = max(proba) * 100
        fake_prob = proba[0] * 100
        real_prob = proba[1] * 100
    else:
        score = model.decision_function(vec)[0]
        confidence = 1 / (1 + np.exp(-abs(score))) * 100
        if pred == 1:
            real_prob = confidence
            fake_prob = 100 - confidence
        else:
            fake_prob = confidence
            real_prob = 100 - confidence
    
    label = "REAL" if pred == 1 else "FAKE"
    status = "✅" if label == expected else "❌"
    
    print(f"\n   {status} Expected: {expected:4s} | Got: {label:4s}")
    print(f"      Real: {real_prob:5.1f}% | Fake: {fake_prob:5.1f}%")
    
    return label == expected

# Run tests
print("\n5. Testing with sample articles...")
print("   " + "-"*66)

tests = [
    (
        """Federal Reserve Maintains Interest Rates at Current Levels 
        The Federal Reserve announced Wednesday that it would maintain interest 
        rates at their current levels for the third consecutive meeting. Fed 
        Chair Jerome Powell stated that the decision was based on recent economic 
        data showing moderate inflation and steady employment growth. The Federal 
        Open Market Committee voted unanimously to keep the federal funds rate 
        in the range of 5.25% to 5.50%. Powell emphasized that the Fed remains 
        committed to bringing inflation down to its 2% target while supporting 
        maximum employment. Market analysts had widely anticipated this decision 
        based on recent economic indicators. Stock markets showed mixed reactions 
        following the announcement, with the Dow Jones Industrial Average closing 
        slightly higher.""",
        "REAL"
    ),

    
    (  """This One Simple Trick Will Make You A MILLIONAIRE Overnight!
          Struggling with money? Not anymore! This SECRET METHOD that banks don't want 
          you to know will make you RICH instantly! Regular people are making $10,000 
          per day from home using this weird loophole! The wealthy elite are FURIOUS 
          that this information is getting out! I made $50,000 in my first week and 
          you can too! No experience needed! This is NOT a scam - it's a proven system! 
           Click here before the government shuts this down! Limited spots available! 
           Act now or regret it forever!""",  "FAKE"),
    
    ("New Study Published in Science Journal",
     "Researchers at the university have published findings in a peer-reviewed journal showing promising results in cancer treatment. The study involved hundreds of patients over several years and demonstrated statistically significant improvements in survival rates. The research team emphasized that further studies are needed.",
     "REAL"),
]

correct = 0
for title, text, expected in tests:
    if test_prediction(title, text, expected):
        correct += 1

# Summary
print("\n" + "="*70)
print(f"TEST RESULTS: {correct}/{len(tests)} correct ({correct/len(tests)*100:.0f}%)")
print("="*70)

if correct == len(tests):
    print("\n🎉 All tests passed! Model is working correctly.")
elif hasattr(model, 'predict_proba'):
    print("\n⚠️  Model is calibrated but some tests failed.")
    print("   This might be normal variation. Try with more diverse examples.")
else:
    print("\n❌ MODEL NEEDS RETRAINING!")
    print("\n   The model is using OLD training that causes wrong predictions.")
    print("\n   REQUIRED ACTION:")
    print("   1. Go to src folder: cd src")
    print("   2. Run training: python train_model.py")
    print("   3. Wait 5-15 minutes for training to complete")
    print("   4. Run this diagnostic again to verify")

print("\n" + "="*70 + "\n")