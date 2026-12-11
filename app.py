import re
import json
import pickle

import numpy as np
import streamlit as st
import nltk
import emoji
import contractions
import torch
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SAVED_DIR = "saved_models"
st.set_page_config(page_title="TweetPulse | COVID-19 Tweet Sentiment", page_icon="💬")

# ---------- NLTK resources ----------
for pkg in ["stopwords", "punkt", "punkt_tab", "wordnet"]:
    nltk.download(pkg, quiet=True)

negation_words = {"not", "no", "nor", "never"}
stop_words = set(stopwords.words("english")) - negation_words
lemmatizer = WordNetLemmatizer()


# ---------- Same preprocessing used in the notebook ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")
    text = text.replace("’", "'")
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


# ---------- Load everything once ----------
@st.cache_resource
def load_keras_assets():
    with open(f"{SAVED_DIR}/keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(f"{SAVED_DIR}/label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    with open(f"{SAVED_DIR}/sequence_config.json") as f:
        config = json.load(f)
    models = {
        "LSTM (BiLSTM)": load_model(f"{SAVED_DIR}/lstm_model.keras"),
        "Simple RNN": load_model(f"{SAVED_DIR}/rnn_model.keras"),
    }
    return tokenizer, encoder, config, models


@st.cache_resource
def load_bert_assets():
    path = f"{SAVED_DIR}/bert_sentiment_model"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tokenizer, model


# ---------- Prediction functions ----------
def predict_keras(text, model_name):
    tokenizer, encoder, config, models = load_keras_assets()
    seq = tokenizer.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(seq, maxlen=config["max_len"],
                           padding=config["padding"], truncating=config["truncating"])
    probs = models[model_name].predict(padded, verbose=0)[0]
    return probs, list(encoder.classes_)


def predict_bert(text):
    tokenizer, model = load_bert_assets()
    _, encoder, _, _ = load_keras_assets()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].numpy()
    return probs, list(encoder.classes_)


# ---------- Design ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Manrope:wght@400;500;700&display=swap');
.stApp {background: radial-gradient(ellipse at 50% -10%, #2b2556 0%, #121330 45%, #090a1b 100%); color: #f3eee3;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 760px; padding-top: 3.5rem;}
.stApp p, .stApp label, .stApp textarea, .stApp button {font-family: 'Manrope', sans-serif;}
.hero {text-align: center; margin-bottom: 2rem;}
.hero .title {font-family: 'Cormorant Garamond', serif; font-size: clamp(3rem, 10vw, 5rem); font-weight: 700; line-height: 1.1;
  background: linear-gradient(110deg, #a8843f, #f6e2a8 45%, #c9a35a); -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p {color: #bdb9d3; font-size: 1.05rem;}
.hero svg {width: 100%; height: 56px;}
.hero path {stroke: #d9b86c; stroke-width: 1.6; fill: none; stroke-dasharray: 900; animation: draw 2.4s ease-out;}
@keyframes draw {from {stroke-dashoffset: 900;} to {stroke-dashoffset: 0;}}
@media (prefers-reduced-motion: reduce) {.hero path, .fill {animation: none !important;}}
.stApp label p {color: #e9d49b !important; font-weight: 700;}
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {background: transparent; border: none;}
.stTextArea textarea {background: #171838 !important; color: #f3eee3 !important; caret-color: #f6e2a8;
  border: 1px solid #6d5c3d !important; border-radius: 14px; padding: 1rem; font-size: 1.05rem;}
.stTextArea textarea:focus {border-color: #f0d68f !important; box-shadow: 0 0 22px #d9b86c40;}
.stTextArea textarea::placeholder {color: #8c89ab;}
.stRadio [role="radiogroup"] {gap: .7rem; flex-wrap: wrap;}
.stRadio [role="radiogroup"] label {border: 1px solid #6d5c3d; border-radius: 999px; padding: .5rem 1.1rem; background: #171838;}
.stRadio [role="radiogroup"] label p {color: #f3eee3 !important; font-weight: 500;}
.stRadio [role="radiogroup"] label:has(input:checked) {border-color: #f0d68f; background: #d9b86c2b;}
.stButton button {width: 100%; padding: .85rem; border: none; border-radius: 14px; margin-top: .6rem;
  background: linear-gradient(110deg, #b8924a, #f6e2a8 50%, #c9a35a); color: #151530;}
.stButton button p {font-weight: 700; font-size: 1.1rem;}
.stButton button:hover {box-shadow: 0 8px 30px #d9b86c55; color: #151530;}
.stButton button:focus-visible {outline: 2px solid #fff; outline-offset: 3px;}
.card {margin-top: 1.8rem; padding: 2rem; border-radius: 22px; background: #ffffff0a; border: 1px solid #d9b86c55; box-shadow: 0 24px 60px #0008;}
.verdict {text-align: center; font-family: 'Cormorant Garamond', serif; font-size: 3.6rem; font-weight: 700; line-height: 1.2;}
.conf {text-align: center; color: #bdb9d3; margin-bottom: 1.6rem;}
.row {display: flex; justify-content: space-between; margin: .9rem 0 .35rem; font-family: 'Manrope', sans-serif;}
.track {height: 9px; border-radius: 9px; background: #ffffff14; overflow: hidden;}
.fill {height: 100%; border-radius: 9px; animation: grow .9s ease-out;}
@keyframes grow {from {width: 0;}}
</style>
""", unsafe_allow_html=True)

# ---------- User interface ----------
st.markdown("""
<div class="hero">
<div class="title">TweetPulse</div>
<svg viewBox="0 0 600 56" preserveAspectRatio="none"><path d="M0 28H220L236 28L248 10L264 50L282 4L298 40L310 28H600"/></svg>
<p>COVID-19 Tweet Sentiment Analysis<br>Enter a tweet or any text, choose a model, and get the predicted sentiment.</p>
</div>
""", unsafe_allow_html=True)

text = st.text_area("Tweet / text", height=150,
                    placeholder="Example: I am not happy with how stores handle the lockdown")
model_choice = st.radio("Choose a model",
                        ["LSTM (BiLSTM)", "Simple RNN", "BERT / DistilBERT"], horizontal=True)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    elif model_choice != "BERT / DistilBERT" and not clean_text(text):
        st.warning("The text has no usable words after cleaning. Try a longer sentence.")
    else:
        with st.spinner("Predicting..."):
            if model_choice == "BERT / DistilBERT":
                probs, classes = predict_bert(text)
            else:
                probs, classes = predict_keras(text, model_choice)

        best = int(np.argmax(probs))
        emojis = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}
        colors = {"Negative": "#f0808a", "Neutral": "#d9c58f", "Positive": "#6fd6a8"}

        bars = "".join(
            f'<div class="row"><span>{name}</span><span>{p:.2%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.2f}%;background:{colors.get(name)}"></div></div>'
            for name, p in zip(classes, probs)
        )
        label = classes[best]
        st.markdown(
            f'<div class="card"><div class="verdict" style="color:{colors.get(label)}">{label} {emojis.get(label, "")}</div>'
            f'<div class="conf">Confidence {probs[best]:.2%}</div>{bars}</div>',
            unsafe_allow_html=True,
        )