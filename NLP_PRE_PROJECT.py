# NLP_pro_pipeline.py

import os
import sys
import subprocess
import pandas as pd
import numpy as np
import spacy
from spacy.tokens import Span
from spacy.pipeline import EntityRuler
from nltk.tag.hmm import HiddenMarkovModelTrainer
from nltk.corpus import treebank
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# -------------------------------
# Auto-install missing packages
# -------------------------------
def install_if_missing(package):
    try:
        __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

for pkg in ["nltk", "pandas", "spacy", "scikit-learn", "transformers"]:
    install_if_missing(pkg)

import nltk
nltk.download("treebank")
nltk.download("punkt")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("C:\\NLP\\PROJECT\\Restaurants_Train_v2.csv")
if "Review" not in df.columns:
    raise ValueError("Dataset must contain a column named 'Review' with text data.")
reviews = df["Review"].dropna().astype(str).tolist()

# -------------------------------
# 1. HMM POS Tagger Baseline
# -------------------------------
trainer = HiddenMarkovModelTrainer()
train_data = list(treebank.tagged_sents()[:200])  # small training set
hmm_tagger = trainer.train_supervised(train_data)

def hmm_extract_aspects_opinions(text):
    tokens = nltk.word_tokenize(text)
    tagged = hmm_tagger.tag(tokens)
    aspects = [w for w, pos in tagged if pos.startswith("NN")]
    opinions = [w for w, pos in tagged if pos.startswith("JJ")]
    return {"aspects": aspects, "opinions": opinions}

# -------------------------------
# 2. Custom NER with spaCy EntityRuler
# -------------------------------
nlp = spacy.load("en_core_web_sm")

ruler = nlp.add_pipe("entity_ruler", before="ner")
patterns = [
    {"label": "ASPECT", "pattern": "service"},
    {"label": "ASPECT", "pattern": "food"},
    {"label": "ASPECT", "pattern": "ambience"},
    {"label": "ASPECT", "pattern": "price"},
    {"label": "ASPECT", "pattern": "staff"},
    {"label": "ASPECT", "pattern": "menu"},
    {"label": "ASPECT", "pattern": "wait time"},
]
ruler.add_patterns(patterns)

def ner_extract(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

# -------------------------------
# 3. TF-IDF vs Dense Embeddings
# -------------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_features=100)
tfidf_matrix = vectorizer.fit_transform(reviews)
tfidf_terms = vectorizer.get_feature_names_out()

def tfidf_top_aspects(n=10):
    return tfidf_terms[:n]

def dense_similar_aspects(query, topn=5):
    doc = nlp(query)
    sims = []
    for term in tfidf_terms:
        term_doc = nlp(term)
        sims.append((term, doc.similarity(term_doc)))
    sims = sorted(sims, key=lambda x: x[1], reverse=True)
    return sims[:topn]

# -------------------------------
# 4. Pretrained ABSA Model
# -------------------------------
absa_pipeline = pipeline("text-classification",
                         model="yangheng/deberta-v3-base-absa-v1.1",
                         tokenizer="yangheng/deberta-v3-base-absa-v1.1")

def run_absa(text):
    doc = nlp(text)
    aspects = [chunk.text for chunk in doc.noun_chunks]
    results = []
    for asp in aspects:
        try:
            res = absa_pipeline(f"{text} [ASP] {asp}")
            results.append((asp, res[0]['label'], res[0]['score']))
        except:
            continue
    return results

# -------------------------------
# Run Options
# -------------------------------
def run_on_dataset():
    output = []
    for review in reviews[:50]:  # limit for speed
        hmm = hmm_extract_aspects_opinions(review)
        ner = ner_extract(review)
        absa = run_absa(review)
        output.append({
            "review": review,
            "hmm_aspects": hmm["aspects"],
            "hmm_opinions": hmm["opinions"],
            "ner_aspects": ner,
            "absa": absa
        })
    df_out = pd.DataFrame(output)
    df_out.to_csv("analysis_results.csv", index=False)
    print("✅ Results saved to analysis_results.csv")

def run_on_input():
    text = input("Enter a restaurant review: ")
    print("\n--- HMM Baseline ---")
    print(hmm_extract_aspects_opinions(text))
    print("\n--- Custom NER ---")
    print(ner_extract(text))
    print("\n--- TF-IDF Explicit Aspects ---")
    print(tfidf_top_aspects())
    print("\n--- Dense Similar Aspects ---")
    print(dense_similar_aspects(text))
    print("\n--- Pretrained ABSA ---")
    print(run_absa(text))

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    print("Choose an option:")
    print("1. Run full pipeline on dataset (save CSV)")
    print("2. Run pipeline on single user input")
    choice = input("Enter choice (1/2): ")
    if choice == "1":
        run_on_dataset()
    else:
        run_on_input()
