import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "cannot"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS
stemmer = PorterStemmer()


def clean_text(text):
    text = str(text).lower().replace("\u2019", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return text.split()


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def preprocess(text):
    return " ".join(stemmer.stem(t) for t in remove_stopwords(tokenize(clean_text(text))))


def predict(model, texts):
    cleaned = [preprocess(t) for t in texts]
    vectors = model.named_steps["tfidf"].transform(cleaned)
    labels = model.named_steps["clf"].predict(vectors)
    return [lab if vectors[i].nnz else None for i, lab in enumerate(labels)], cleaned
