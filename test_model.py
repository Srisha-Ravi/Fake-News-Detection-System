import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

news = "Government announces new education policy for students"
vector = vectorizer.transform([news])
prediction = model.predict(vector)

print("Prediction:", "REAL" if prediction[0] == 1 else "FAKE")
