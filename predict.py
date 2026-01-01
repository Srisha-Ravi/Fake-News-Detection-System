import joblib
import re
import sys
import os

# -----------------------------
# Load Model & Vectorizer
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
except FileNotFoundError:
    print("❌ Error: Model files not found!")
    print("Please run train_model.py first to generate the model files.")
    sys.exit(1)

# -----------------------------
# Text Cleaning (MUST match training)
# -----------------------------
def clean_text(text):
    """Clean text - must match training preprocessing"""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# Prediction Function
# -----------------------------
def predict_news(text):
    """Predict if news is real or fake"""

    # Clean text
    text_clean = clean_text(text)

    if len(text_clean) < 10:
        return "ERROR: Text too short after cleaning", 0.0, 0.0, 0.0

    # Vectorize
    vec = vectorizer.transform([text_clean])

    # ✅ FIX: Get prediction FIRST
    pred = model.predict(vec)[0]

    # Get probabilities (only if supported)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        fake_prob = proba[0] * 100
        real_prob = proba[1] * 100
        confidence = max(proba) * 100
    else:
        # Fallback for models without predict_proba
        fake_prob = 0.0
        real_prob = 0.0
        confidence = 100.0

    # Determine label
    if pred == 1:
        label = "REAL NEWS"
    else:
        label = "FAKE NEWS"

    return label, confidence, fake_prob, real_prob


# -----------------------------
# Main Execution
# -----------------------------
def main():
    print("\n" + "="*60)
    print("📰 FAKE NEWS DETECTION SYSTEM")
    print("="*60)
    
    # Check if input is piped
    if not sys.stdin.isatty():
        # Input is piped (e.g., from file or echo)
        article = sys.stdin.read().strip()
    else:
        # Interactive mode - better instructions
        print("\n🔹 INTERACTIVE MODE")
        print("\nOption 1: Type/paste your article, then type 'END' on a new line")
        print("Option 2: Press Ctrl+D (Linux/Mac) or Ctrl+Z+Enter (Windows)\n")
        print("-"*60)
        
        lines = []
        try:
            while True:
                try:
                    line = input()
                    if line.strip().upper() == 'END':
                        break
                    lines.append(line)
                except EOFError:
                    # Ctrl+D or Ctrl+Z pressed
                    break
        except KeyboardInterrupt:
            print("\n\n❌ Operation cancelled.")
            sys.exit(0)
        
        article = '\n'.join(lines).strip()
    
    if not article:
        print("❌ Error: No input provided.")
        sys.exit(1)
    
    if len(article) < 50:
        print("⚠️  Warning: Article is very short. Results may be less reliable.\n")
    
    # Make prediction
    label, confidence, fake_prob, real_prob = predict_news(article)
    
    if "ERROR" in label:
        print(f"\n❌ {label}")
        sys.exit(1)
    
    # Display results
    print("\n" + "="*60)
    print("ANALYSIS RESULTS")
    print("="*60)
    
    if label == "REAL NEWS":
        print(f"\n✅ Prediction: {label}")
    else:
        print(f"\n❌ Prediction: {label}")
    
    print(f"\nConfidence Score: {confidence:.2f}%")
    
    print("\nProbability Breakdown:")
    print(f"  • Real News: {real_prob:.2f}%")
    print(f"  • Fake News: {fake_prob:.2f}%")
    
    # Confidence interpretation
    print("\nConfidence Level:")
    if confidence >= 85:
        print("  🟢 HIGH - Model is very confident in this prediction")
    elif confidence >= 70:
        print("  🟡 MODERATE - Model has reasonable confidence")
    elif confidence >= 55:
        print("  🟠 LOW - Model is somewhat uncertain")
    else:
        print("  🔴 VERY LOW - Mixed signals, verify from trusted sources")
    
    print("\n" + "="*60)
    print("⚠️  Note: This is an AI prediction. Always verify important")
    print("    news from multiple trusted sources.")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()