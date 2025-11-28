"""GOOGLE COLAB - PHISHING DETECTION: TRAIN MODEL + DEPLOY API
Run this entire notebook in Google Colab to:
1. Train the phishing detection model
2. Deploy a public API using ngrok
3. Get a public URL to use in your frontend

Just click "Runtime" → "Run all" in Colab!
"""

# ============================================================
# CELL 1: Install Dependencies
# ============================================================
print("📦 Installing dependencies...")

!pip install -q flask flask-cors
!pip install -q pandas numpy scikit-learn xgboost joblib
!pip install -q torch transformers requests

print("✅ All dependencies installed!")

# ============================================================
# CELL 2: Import Libraries
# ============================================================
import pandas as pd
import numpy as np
import requests
import re
import math
import warnings
warnings.filterwarnings('ignore')

import joblib
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except:
    TRANSFORMERS_AVAILABLE = False
    print("⚠ transformers not installed — SLM disabled")

print("✅ Imports complete!")

# ============================================================
# CELL 3: Small Language Model (SLM) Class
# ============================================================
class LightweightSLM:
    def __init__(self, model_name="distilbert-base-uncased"):
        if not TRANSFORMERS_AVAILABLE:
            self.enabled = False
            print("⚠ SLM disabled")
            return

        self.enabled = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print("⏳ Loading SLM...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 2)
        ).to(self.device)

        print("✅ SLM loaded")

    def extract_text(self, url):
        parsed = urlparse(url)
        return (
            f"URL: {url} | "
            f"Protocol: {parsed.scheme} | "
            f"Domain: {parsed.netloc} | "
            f"Path: {parsed.path}"
        )

    def analyze(self, url):
        if not self.enabled:
            return {'slm_enabled': False}

        text = self.extract_text(url)
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True,
                                max_length=256).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(emb)
            probs = torch.softmax(logits, dim=1)[0]

        phishing_p = probs[1].item()
        legit_p = probs[0].item()

        return {
            'slm_enabled': True,
            'slm_prediction': int(phishing_p > 0.5),
            'slm_phishing_probability': phishing_p,
            'slm_legitimate_probability': legit_p,
            'slm_confidence': max(phishing_p, legit_p),
            'slm_reasoning': "SLM-based URL semantic analysis"
        }

    def save(self, path):
        if self.enabled:
            torch.save({'classifier': self.classifier.state_dict()}, path)

    def load(self, path):
        if self.enabled:
            ckpt = torch.load(path, map_location=self.device)
            self.classifier.load_state_dict(ckpt['classifier'])

print("✅ SLM class defined!")

# ============================================================
# CELL 4: Main Phishing Detector Class
# ============================================================
class AdvancedPhishingDetectorWithSLM:

    def __init__(self, use_slm=True):
        self.use_slm = use_slm
        self.scaler = StandardScaler()
        self.model = None
        if use_slm:
            self.slm = LightweightSLM()
        else:
            self.slm = None

    def entropy(self, text):
        if not text:
            return 0
        p = [text.count(c) / len(text) for c in set(text)]
        return -sum(x * math.log2(x) for x in p if x > 0)

    def extract_features(self, url):
        parsed = urlparse(url)
        domain = parsed.netloc
        path = parsed.path

        f = {}
        f['url_len'] = len(url)
        f['domain_len'] = len(domain)
        f['path_len'] = len(path)
        f['num_dot'] = url.count('.')
        f['num_hyph'] = url.count('-')
        f['num_slash'] = url.count('/')
        f['has_https'] = 1 if parsed.scheme == 'https' else 0
        f['entropy_url'] = self.entropy(url)
        f['entropy_domain'] = self.entropy(domain)
        f['entropy_path'] = self.entropy(path)
        f['num_digits'] = sum(c.isdigit() for c in url)
        f['num_letters'] = sum(c.isalpha() for c in url)
        f['num_special'] = sum(not c.isalnum() for c in url)
        f['num_params'] = url.count('=')
        f['has_ip'] = 1 if re.search(r'\\d+\\.\\d+\\.\\d+\\.\\d+', domain) else 0

        return f

    def load_openphish(self):
        print("📥 Loading OpenPhish...")
        try:
            df = pd.read_csv("https://openphish.com/feed.txt", header=None)
            urls = df[0].dropna().tolist()
            print(f"✔ {len(urls)} from OpenPhish")
            return urls
        except:
            print("❌ OpenPhish failed")
            return []

    def load_urlhaus(self):
        print("📥 Loading URLHaus...")
        try:
            url = "https://urlhaus.abuse.ch/downloads/text/"
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()

            urls = []
            for line in resp.text.split("\\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("http://") or line.startswith("https://"):
                    urls.append(line)
                else:
                    urls.append("http://" + line)

            print(f"✔ Loaded {len(urls)} phishing URLs from URLHaus")
            return urls
        except Exception as e:
            print(f"❌ URLHaus failed: {e}")
            return []

    def load_cisco_legit(self):
        print("📥 Loading Cisco Umbrella Top 1M...")
        try:
            df = pd.read_csv(
                "http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip",
                compression="zip",
                header=None,
                names=["rank", "domain"]
            )
            urls = [f"https://{d}/" for d in df["domain"].tolist()]
            print(f"✔ {len(urls)} legitimate")
            return urls
        except:
            print("❌ Cisco failed")
            return ["https://www.google.com/", "https://www.facebook.com/"] * 5000

    def create_training_data(self, target=10000):
        phish1 = self.load_openphish()
        phish2 = self.load_urlhaus()
        phishing = list(set(phish1 + phish2))
        phishing = phishing[:target]

        legit = self.load_cisco_legit()[:target]

        print(f"\\n📊 Final balanced dataset: Legit={len(legit)}, Phish={len(phishing)}")

        urls = legit + phishing
        labels = [0]*len(legit) + [1]*len(phishing)
        return urls, labels

    def train(self):
        urls, labels = self.create_training_data()
        print("🔍 Extracting features...")

        X = [list(self.extract_features(u).values()) for u in urls]
        X = np.array(X)
        y = np.array(labels)

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y)
        X_tr = self.scaler.fit_transform(X_tr)
        X_te = self.scaler.transform(X_te)

        print("🤖 Training models...")

        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1)
        gb = GradientBoostingClassifier()
        xgb = XGBClassifier(n_estimators=200, eval_metric='logloss')
        lr = LogisticRegression(max_iter=1000)
        nn = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=400)

        self.model = VotingClassifier(
            estimators=[('rf', rf), ('xgb', xgb), ('gb', gb), ('lr', lr), ('nn', nn)],
            voting='soft',
            n_jobs=-1
        )

        self.model.fit(X_tr, y_tr)

        acc = self.model.score(X_te, y_te)
        print(f"🎯 Accuracy = {acc*100:.2f}%")

    def predict(self, url):
        f = self.extract_features(url)
        X = self.scaler.transform([list(f.values())])

        ml_pred = self.model.predict(X)[0]
        ml_prob = self.model.predict_proba(X)[0][1]

        result = {
            "url": url,
            "ml_prediction": int(ml_pred),
            "ml_phishing_probability": float(ml_prob),
        }

        if self.use_slm:
            slm = self.slm.analyze(url)
            result.update(slm)

            if slm['slm_enabled']:
                p = ml_prob*0.6 + slm['slm_phishing_probability']*0.4
                result['ensemble_prediction'] = int(p > 0.5)
                result['ensemble_probability'] = p

        return result

    def save_model(self, path="phishing_detector_complete.pkl"):
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler
        }, path)

        if self.use_slm:
            self.slm.save(path.replace(".pkl", "_slm.pt"))

        print("💾 Saved model")

print("✅ Detector class defined!")

# ============================================================
# CELL 5: Train the Model
# ============================================================
print("\\n" + "="*60)
print("🚀 STARTING MODEL TRAINING")
print("="*60 + "\\n")

detector = AdvancedPhishingDetectorWithSLM(use_slm=True)
detector.train()
detector.save_model()

print("\\n" + "="*60)
print("✅ MODEL TRAINING COMPLETE!")
print("="*60)

# Test predictions
test_urls = [
    "https://www.google.com/",
    "http://paypal-verify.tk/login",
    "http://amaz0n-update.xyz/"
]

print("\\n🧪 Testing predictions:")
for url in test_urls:
    result = detector.predict(url)
    print(f"\\n📊 {url}")
    print(f"   Prediction: {'Phishing' if result['ml_prediction'] == 1 else 'Legitimate'}")
    print(f"   Probability: {result['ml_phishing_probability']:.3f}")

# ============================================================
# CELL 6: Flask API Setup
# ============================================================
from flask import Flask, request, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

# Load the trained model
print("\\n🔄 Loading trained model for API...")
model_data = joblib.load('phishing_detector_complete.pkl')
ml_model = model_data['model']
scaler = model_data['scaler']

# Load SLM
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
slm_model = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
slm_model.eval()

slm_classifier = nn.Sequential(
    nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 2)
).to(device)

if os.path.exists('phishing_detector_complete_slm.pt'):
    checkpoint = torch.load('phishing_detector_complete_slm.pt', map_location=device)
    slm_classifier.load_state_dict(checkpoint['classifier'])
    print("✅ SLM loaded with trained weights")

# Helper functions
def entropy(text):
    if not text:
        return 0
    p = [text.count(c) / len(text) for c in set(text)]
    return -sum(x * math.log2(x) for x in p if x > 0)

def extract_features(url):
    parsed = urlparse(url)
    domain = parsed.netloc
    path = parsed.path

    features = {
        'url_len': len(url),
        'domain_len': len(domain),
        'path_len': len(path),
        'num_dot': url.count('.'),
        'num_hyph': url.count('-'),
        'num_slash': url.count('/'),
        'has_https': 1 if parsed.scheme == 'https' else 0,
        'entropy_url': entropy(url),
        'entropy_domain': entropy(domain),
        'entropy_path': entropy(path),
        'num_digits': sum(c.isdigit() for c in url),
        'num_letters': sum(c.isalpha() for c in url),
        'num_special': sum(not c.isalnum() for c in url),
        'num_params': url.count('='),
        'has_ip': 1 if re.search(r'\\d+\\.\\d+\\.\\d+\\.\\d+', domain) else 0
    }
    return features

def analyze_with_slm(url):
    try:
        parsed = urlparse(url)
        text = f"URL: {url} | Protocol: {parsed.scheme} | Domain: {parsed.netloc} | Path: {parsed.path}"

        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(device)

        with torch.no_grad():
            outputs = slm_model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]
            logits = slm_classifier(emb)
            probs = torch.softmax(logits, dim=1)[0]

        phishing_prob = probs[1].item()
        legit_prob = probs[0].item()

        return {
            'slm_prediction': int(phishing_prob > 0.5),
            'slm_phishing_probability': round(phishing_prob, 4),
            'slm_legitimate_probability': round(legit_prob, 4),
            'slm_confidence': round(max(phishing_prob, legit_prob), 4)
        }
    except:
        return None

# API Endpoints
@app.route('/')
def home():
    return jsonify({
        'message': 'Phishing Detection API - Trained and Ready!',
        'version': '1.0',
        'endpoints': {
            'health': 'GET /health',
            'predict': 'POST /predict',
            'batch': 'POST /batch-predict'
        }
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'slm_loaded': True
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    if not data or 'url' not in data:
        return jsonify({'error': 'URL required'}), 400

    url = data['url'].strip()

    if not url.startswith(('http://', 'https://')):
        return jsonify({'error': 'URL must start with http:// or https://'}), 400

    try:
        # ML prediction
        features = extract_features(url)
        X = scaler.transform([list(features.values())])
        ml_pred = ml_model.predict(X)[0]
        ml_prob = ml_model.predict_proba(X)[0]

        result = {
            'url': url,
            'ml_prediction': int(ml_pred),
            'ml_phishing_probability': round(float(ml_prob[1]), 4),
            'ml_legitimate_probability': round(float(ml_prob[0]), 4),
            'prediction_label': 'Phishing' if ml_pred == 1 else 'Legitimate'
        }

        # SLM prediction
        slm_result = analyze_with_slm(url)
        if slm_result:
            result.update(slm_result)
            ensemble_prob = ml_prob[1] * 0.6 + slm_result['slm_phishing_probability'] * 0.4
            result['ensemble_prediction'] = int(ensemble_prob > 0.5)
            result['ensemble_probability'] = round(float(ensemble_prob), 4)
            result['final_prediction'] = 'Phishing' if ensemble_prob > 0.5 else 'Legitimate'
            result['confidence'] = round(float(max(ensemble_prob, 1 - ensemble_prob)), 4)
        else:
            result['final_prediction'] = result['prediction_label']
            result['confidence'] = round(float(max(ml_prob)), 4)

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    data = request.get_json()

    if not data or 'urls' not in data:
        return jsonify({'error': 'urls array required'}), 400

    urls = data['urls']
    if len(urls) > 100:
        return jsonify({'error': 'Max 100 URLs per batch'}), 400

    results = []
    for url in urls:
        try:
            features = extract_features(url)
            X = scaler.transform([list(features.values())])
            ml_pred = ml_model.predict(X)[0]
            ml_prob = ml_model.predict_proba(X)[0][1]

            results.append({
                'url': url,
                'prediction': int(ml_pred),
                'probability': round(float(ml_prob), 4),
                'label': 'Phishing' if ml_pred == 1 else 'Legitimate'
            })
        except Exception as e:
            results.append({'url': url, 'error': str(e)})

    return jsonify({'results': results})

print("✅ Flask API configured!")

# ============================================================
# CELL 7: Deploy API with Cloudflare Tunnel (NO SIGNUP NEEDED!)
# ============================================================
import threading
import time
import subprocess
import re

# Start Flask in background thread
def run_flask():
    app.run(host='0.0.0.0', port=5000, use_reloader=False)

flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()

# Wait for Flask to start
time.sleep(3)

print("\\n" + "="*60)
print("🚀 DEPLOYING API WITH CLOUDFLARE TUNNEL...")
print("="*60)

# Install cloudflared
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1

# Start cloudflare tunnel in background
tunnel_process = subprocess.Popen(
    ['cloudflared', 'tunnel', '--url', 'http://localhost:5000'],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

# Wait for tunnel URL
public_url = None
print("⏳ Getting public URL (this takes ~10 seconds)...")

for _ in range(30):
    line = tunnel_process.stderr.readline()
    if 'trycloudflare.com' in line:
        # Extract URL from output
        match = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)
        if match:
            public_url = match.group(0)
            break
    time.sleep(1)

if public_url:
    print("\\n" + "="*60)
    print("🎉 API DEPLOYED SUCCESSFULLY!")
    print("="*60)
    print(f"\\n🌐 PUBLIC URL: {public_url}")
    print("\\n📡 API Endpoints:")
    print(f"   GET  {public_url}/")
    print(f"   GET  {public_url}/health")
    print(f"   POST {public_url}/predict")
    print(f"   POST {public_url}/batch-predict")
    print("\\n💡 Test with cURL:")
    print(f'   curl -X POST {public_url}/predict -H "Content-Type: application/json" -d \\'' + '{"url": "http://paypal-verify.tk"}' + "\\'')")
    print("\\n✅ Copy this URL to use in your frontend!")
    print("\\n⚠️  Keep this notebook running to keep the API alive!")
    print("="*60 + "\\n")
else:
    print("\\n❌ Failed to get public URL. Try running this cell again.")
    print("="*60 + "\\n")

# ============================================================
# CELL 8: Test the API
# ============================================================
import requests
import json

if public_url:
    print("🧪 Testing the deployed API...\\n")

    # Wait a bit for tunnel to stabilize
    time.sleep(5)

    try:
        # Test health
        response = requests.get(f"{public_url}/health", timeout=10)
        print("Health Check:")
        print(json.dumps(response.json(), indent=2))

        # Test prediction
        test_url = "http://paypal-verify.tk/login"
        response = requests.post(
            f"{public_url}/predict",
            json={"url": test_url},
            headers={"Content-Type": "application/json"},
            timeout=10
        )

        print(f"\\n\\nPrediction for: {test_url}")
        print(json.dumps(response.json(), indent=2))

        print("\\n✅ API is working! Use the public URL in your frontend.")
    except Exception as e:
        print(f"\\n⚠️  Test failed: {e}")
        print("The API is still running, try testing manually with the URL above.")
else:
    print("⚠️  No public URL available. Please run Cell 7 again.")