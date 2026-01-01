import pandas as pd
import json
import os
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# -----------------------------
# Text Cleaning Function (MUST match prediction)
# -----------------------------
def clean_text(text):
    """Clean text consistently for training and prediction"""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)  # Remove URLs
    text = re.sub(r"<.*?>", "", text)  # Remove HTML tags
    text = re.sub(r"[^a-z\s]", "", text)  # Keep only letters and spaces
    text = re.sub(r"\s+", " ", text).strip()  # Remove extra whitespace
    return text

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

print("📁 Loading datasets...")

# -----------------------------
# Load fake vs real dataset
# -----------------------------
fake_df = pd.read_csv(os.path.join(DATA_DIR, "fake_vs_real", "fake.csv"))
true_df = pd.read_csv(os.path.join(DATA_DIR, "fake_vs_real", "true.csv"))

fake_df['label'] = 0  # FAKE
true_df['label'] = 1  # REAL

# Ensure we have a 'text' column
if 'text' not in fake_df.columns:
    # Try common column names
    text_col = next((col for col in fake_df.columns if col.lower() in ['text', 'content', 'article', 'body']), fake_df.columns[0])
    fake_df.rename(columns={text_col: 'text'}, inplace=True)
    
if 'text' not in true_df.columns:
    text_col = next((col for col in true_df.columns if col.lower() in ['text', 'content', 'article', 'body']), true_df.columns[0])
    true_df.rename(columns={text_col: 'text'}, inplace=True)

# Combine title and text if available for better context
for df in [fake_df, true_df]:
    if 'title' in df.columns:
        df['text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

fake_real = pd.concat([fake_df[['text', 'label']], true_df[['text', 'label']]], ignore_index=True)
print(f"✓ Fake vs Real: {len(fake_real)} articles ({(fake_real['label']==0).sum()} fake, {(fake_real['label']==1).sum()} real)")

# -----------------------------
# Load Liar Dataset
# -----------------------------
try:
    liar_train = pd.read_csv(os.path.join(DATA_DIR, "liar", "train.tsv"), sep='\t', header=None, names=[
        'id','label_text','statement','subject','speaker','job_title','state','party','barely_true','false','half_true','mostly_true','pants_on_fire','context'
    ])
    liar_valid = pd.read_csv(os.path.join(DATA_DIR, "liar", "valid.tsv"), sep='\t', header=None, names=liar_train.columns)
    liar_test = pd.read_csv(os.path.join(DATA_DIR, "liar", "test.tsv"), sep='\t', header=None, names=liar_train.columns)

    liar = pd.concat([liar_train, liar_valid, liar_test], ignore_index=True)

    # Improved label mapping - more nuanced
    label_map_liar = {
        'true': 1,
        'mostly-true': 1,
        'half-true': 1,  # Changed: half-true is closer to real than fake
        'barely-true': 0,
        'false': 0,
        'pants-fire': 0
    }
    liar['label'] = liar['label_text'].map(lambda x: label_map_liar.get(str(x).lower(), 0))
    liar['text'] = liar['statement'].fillna('') + ' ' + liar['subject'].fillna('')
    liar = liar[['text','label']].dropna()
    
    print(f"✓ Liar Dataset: {len(liar)} statements ({(liar['label']==0).sum()} fake, {(liar['label']==1).sum()} real)")
except Exception as e:
    print(f"⚠️ Warning: Could not load Liar dataset: {e}")
    liar = pd.DataFrame(columns=['text', 'label'])

# -----------------------------
# Load Spalty Dataset
# -----------------------------
try:
    spalty_path = os.path.join(DATA_DIR, "spalty", "news_category_dataset_v3.json")
    
    # Try loading as JSON Lines (one JSON object per line)
    spalty_data = []
    with open(spalty_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                spalty_data.append(json.loads(line.strip()))
            except:
                pass
    
    # If that didn't work, try loading as a single JSON array
    if not spalty_data:
        with open(spalty_path, 'r', encoding='utf-8') as f:
            spalty_data = json.load(f)
    
    spalty_texts = []
    spalty_labels = []
    
    for item in spalty_data:
        # Flexible key matching
        text_keys = ['text', 'headline', 'short_description', 'description', 'content']
        label_keys = ['label', 'category', 'class']
        
        text = None
        for key in text_keys:
            if key in item:
                text = item[key]
                break
        
        label = None
        for key in label_keys:
            if key in item:
                label_val = str(item[key]).upper()
                if label_val in ['REAL', 'TRUE', '1']:
                    label = 1
                elif label_val in ['FAKE', 'FALSE', '0']:
                    label = 0
                break
        
        if text and label is not None:
            spalty_texts.append(text)
            spalty_labels.append(label)
    
    spalty_df = pd.DataFrame({'text': spalty_texts, 'label': spalty_labels})
    print(f"✓ Spalty Dataset: {len(spalty_df)} articles ({(spalty_df['label']==0).sum()} fake, {(spalty_df['label']==1).sum()} real)")
    
except Exception as e:
    print(f"⚠️ Warning: Could not load Spalty dataset: {e}")
    spalty_df = pd.DataFrame(columns=['text', 'label'])

# -----------------------------
# Merge All Datasets
# -----------------------------
all_data = pd.concat([fake_real, liar, spalty_df], ignore_index=True)
all_data = all_data.dropna(subset=['text'])
all_data = all_data[all_data['text'].str.len() > 20]  # Filter very short texts

print(f"\n📊 Total Dataset: {len(all_data)} articles")
print(f"   - FAKE: {(all_data['label']==0).sum()} ({(all_data['label']==0).sum()/len(all_data)*100:.1f}%)")
print(f"   - REAL: {(all_data['label']==1).sum()} ({(all_data['label']==1).sum()/len(all_data)*100:.1f}%)")

# -----------------------------
# Apply Text Cleaning
# -----------------------------
print("\n🧹 Cleaning text data...")
all_data['text_clean'] = all_data['text'].apply(clean_text)
all_data = all_data[all_data['text_clean'].str.len() > 10]  # Remove empty after cleaning

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
print("🔢 Vectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),  # Reduced from (1,3) for better generalization
    stop_words='english',
    min_df=2,  # Ignore very rare terms
    max_df=0.95  # Ignore very common terms
)

X = vectorizer.fit_transform(all_data['text_clean'])
y = all_data['label']

# -----------------------------
# Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n🔄 Training set: {X_train.shape[0]} samples")
print(f"🔄 Test set: {X_test.shape[0]} samples")

# -----------------------------
# Train SVM Model with Calibration
# -----------------------------
print("\n🤖 Training SVM model...")
from sklearn.calibration import CalibratedClassifierCV

svm_base = SVC(
    kernel='linear',
    C=1.0,
    class_weight='balanced',
    random_state=42
)

# Use calibration for better probability estimates
svm_model = CalibratedClassifierCV(svm_base, cv=3, method='sigmoid')
svm_model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
print("\n📈 Evaluating model...")
y_pred = svm_model.predict(X_test)
y_proba = svm_model.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"             Predicted FAKE  Predicted REAL")
print(f"Actual FAKE       {cm[0][0]:5d}         {cm[0][1]:5d}")
print(f"Actual REAL       {cm[1][0]:5d}         {cm[1][1]:5d}")

# -----------------------------
# Save Model & Vectorizer
# -----------------------------
print("\n💾 Saving model and vectorizer...")
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(svm_model, os.path.join(MODEL_DIR, "fake_news_model.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))

print("\n✅ Model and Vectorizer saved successfully!")
print(f"📁 Model location: {os.path.join(MODEL_DIR, 'fake_news_model.pkl')}")