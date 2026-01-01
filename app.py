import streamlit as st
import joblib
import os
import re
import numpy as np

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# -----------------------------
# Load Model & Vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

model, vectorizer = load_model()

# Check if model has predict_proba (calibrated model)
HAS_PROBA = hasattr(model, 'predict_proba')

if not HAS_PROBA:
    st.warning("⚠️ Using legacy model. Please retrain with updated train_model.py for better accuracy!")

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
def get_prediction(vec):
    """Get prediction and confidence - works with old and new models"""
    pred = model.predict(vec)[0]
    
    if HAS_PROBA:
        # New calibrated model - use predict_proba
        proba = model.predict_proba(vec)[0]
        fake_prob = proba[0] * 100
        real_prob = proba[1] * 100
        confidence = max(proba) * 100
    else:
        # Old model - use decision_function as fallback
        score = model.decision_function(vec)[0]
        # Convert to pseudo-probabilities using sigmoid
        confidence = 1 / (1 + np.exp(-abs(score)))
        confidence = confidence * 100
        
        if pred == 1:
            real_prob = confidence
            fake_prob = 100 - confidence
        else:
            fake_prob = confidence
            real_prob = 100 - confidence
    
    return pred, confidence, fake_prob, real_prob

# -----------------------------
# App Layout
# -----------------------------
st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection System")
st.write("This application uses **Machine Learning (SVM)** trained on multiple datasets to classify news articles as Real or Fake.")

st.markdown("---")

# User Input
news_input = st.text_area(
    "Paste a news article below:",
    height=220,
    placeholder="Enter a complete news article with headline and content..."
)

if st.button("🔍 Analyze News", type="primary"):
    if len(news_input.strip()) < 50:
        st.warning("⚠️ Please enter a longer article (at least 50 characters) for reliable prediction.")
    else:
        with st.spinner("Analyzing article..."):
            # Clean text
            cleaned = clean_text(news_input)
            
            if len(cleaned) < 10:
                st.error("❌ The article contains too little meaningful text after cleaning. Please provide more content.")
            else:
                # Vectorize
                vec = vectorizer.transform([cleaned])
                
                # Get prediction
                pred, confidence, fake_prob, real_prob = get_prediction(vec)
                
                # Display results
                st.markdown("---")
                st.subheader("Analysis Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if pred == 1:
                        st.success("### ✅ REAL NEWS")
                        st.metric("Confidence", f"{confidence:.1f}%", delta="Reliable")
                    else:
                        st.error("### ❌ FAKE NEWS")
                        st.metric("Confidence", f"{confidence:.1f}%", delta="Unreliable")
                
                with col2:
                    # Show probability breakdown
                    st.write("**Probability Breakdown:**")
                    st.progress(real_prob / 100, text=f"Real: {real_prob:.1f}%")
                    st.progress(fake_prob / 100, text=f"Fake: {fake_prob:.1f}%")
                
                # Interpretation
                st.markdown("---")
                st.subheader("💡 Interpretation")
                
                if confidence >= 85:
                    st.info("🟢 **High Confidence**: The model is very confident in this prediction.")
                elif confidence >= 70:
                    st.info("🟡 **Moderate Confidence**: The model has reasonable confidence in this prediction.")
                elif confidence >= 55:
                    st.warning("🟠 **Low Confidence**: The model is somewhat uncertain. Consider verifying from multiple sources.")
                else:
                    st.warning("🔴 **Very Low Confidence**: The article has mixed signals. Please verify carefully from trusted sources.")
                
                # Additional info
                with st.expander("ℹ️ How to interpret results"):
                    st.write("""
                    - **Real News**: The article appears to follow journalistic standards and contains verifiable information.
                    - **Fake News**: The article may contain misinformation, biased content, or unverifiable claims.
                    - **Confidence Score**: Higher scores indicate stronger certainty in the prediction.
                    
                    **Important**: This is an AI prediction and may not be 100% accurate. Always verify important news from multiple trusted sources.
                    """)

st.markdown("---")

# Additional features
with st.expander("📚 About This System"):
    st.write("""
    This fake news detection system uses Support Vector Machine (SVM) trained on:
    - **Fake vs Real News Dataset**: Labeled news articles
    - **Liar Dataset**: Political statements with fact-checking labels
    - **Additional News Datasets**: Categorized news articles
    
    The model analyzes text patterns, word usage, and linguistic features to determine authenticity.
    
    **Limitations**:
    - Works best with complete articles (not just headlines)
    - May not detect sophisticated misinformation
    - Context and source credibility are not considered
    - Should be used as one tool among many for fact-checking
    """)

# Retrain reminder
if not HAS_PROBA:
    st.markdown("---")
    st.error("""
    **⚠️ ACTION REQUIRED**: Your model needs retraining for optimal performance!
    
    Run this command to retrain with the updated code:
    ```bash
    cd src
    python train_model.py
    ```
    """)
