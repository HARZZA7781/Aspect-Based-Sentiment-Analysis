# ===============================
# Aspect-Based Sentiment Analysis Project
# Streamlit Version (Restaurant Dataset) [Fixed]
# ===============================

import streamlit as st
import spacy
import subprocess
import sys
from transformers import pipeline

# -------------------------------
# Auto-install spaCy model if missing
# -------------------------------
def load_spacy_model(model_name="en_core_web_sm"):
    try:
        return spacy.load(model_name)
    except OSError:
        print(f"Downloading spaCy model '{model_name}'...")
        subprocess.check_call([sys.executable, "-m", "spacy", "download", model_name])
        return spacy.load(model_name)

# Load spaCy for NER and dependency parsing
nlp_ner = load_spacy_model()

# ---------- Auto Install Missing Packages ----------
def install_and_import(package, import_name=None):
    import importlib
    try:
        return importlib.import_module(import_name if import_name else package)
    except ImportError:
        print(f" Installing missing package: {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return importlib.import_module(import_name if import_name else package)

# Core packages
nltk = install_and_import("nltk")
spacy = install_and_import("spacy")
torch = install_and_import("torch")
sns = install_and_import("seaborn")
plt = install_and_import("matplotlib.pyplot", "matplotlib.pyplot")
pd = install_and_import("pandas")
nx = install_and_import("networkx")
st = install_and_import("streamlit")
transformers = install_and_import("transformers")
sklearn = install_and_import("sklearn")

# ---------- NLTK Setup ----------
nltk.download("punkt", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)

# ---------- SpaCy Setup ----------
try:
    nlp = spacy.load("en_core_web_md")  # use medium model with vectors
except OSError:
    print(" Downloading 'en_core_web_md' model...")
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_md"])
    nlp = spacy.load("en_core_web_md")

from nltk import pos_tag, word_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from spacy.matcher import PhraseMatcher
from spacy.tokens import Span
import torch.nn.functional as F

# -----------------------------
# Load pretrained ABSA model with tokenizer fix
# -----------------------------
@st.cache_resource
def load_absa_model():
    try:
        MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        return tokenizer, model
    except Exception as e:
        st.error(f"Failed to load ABSA model: {e}")
        MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        return tokenizer, model

tokenizer, model = load_absa_model()
label_map = {0: "negative", 1: "neutral", 2: "positive"}

# -----------------------------
# Load dataset with error handling
# -----------------------------
@st.cache_data
def load_dataset():
    try:
        dataset_path = "Restaurants_Train_v2.csv"
        df = pd.read_csv(dataset_path)
        
        if "text" in df.columns:
            corpus = df["text"].dropna().astype(str).tolist()
        else:
            corpus = df.iloc[:, 0].dropna().astype(str).tolist()
        return corpus
    except FileNotFoundError:
        st.warning(" Dataset file not found. Using sample data.")
        return [
            "The service was excellent but the food was average.",
            "Great pizza and friendly staff, but the ambience was noisy.",
            "Terrible food quality and slow service.",
            "Amazing atmosphere and delicious meals.",
            "The price was reasonable but the portion size was small."
        ]

corpus = load_dataset()

# -----------------------------
# Baseline 1: HMM POS-based extraction
# -----------------------------
def hmm_extract_aspects_opinions(sentence):
    try:
        tokens = word_tokenize(sentence)
        tagged = pos_tag(tokens)
        aspects = [w.lower() for w, t in tagged if t.startswith("NN")]  
        opinions = [w.lower() for w, t in tagged if t.startswith("JJ")] 
        return list(set(aspects)), list(set(opinions))
    except Exception as e:
        st.error(f"HMM extraction failed: {e}")
        return [], []

# -----------------------------
# Baseline 2: Custom NER for features
# -----------------------------
nlp_ner = spacy.load("en_core_web_sm")
matcher = PhraseMatcher(nlp_ner.vocab)
product_features = ["battery life", "screen", "camera", "service", "pizza", "price", "food", "ambience", "staff", "atmosphere"]
patterns = [nlp_ner.make_doc(feat) for feat in product_features]
matcher.add("PRODUCT_FEATURE", patterns)

def extract_custom_ner(sentence):
    try:
        doc = nlp_ner(sentence)
        matches = matcher(doc)
        ents = []
        for match_id, start, end in matches:
            span = Span(doc, start, end, label="PRODUCT_FEATURE")
            ents.append(span.text.lower())
        return list(set(ents))
    except Exception as e:
        st.error(f"Custom NER failed: {e}")
        return []

# -----------------------------
# Baseline 3: SpaCy noun chunks
# -----------------------------
def extract_aspects_spacy(sentence):
    try:
        doc = nlp(sentence)
        aspects = []
        for chunk in doc.noun_chunks:
            if len(chunk.text.strip()) > 1:
                aspects.append(chunk.text.lower())
        return list(set(aspects))
    except Exception as e:
        st.error(f"SpaCy extraction failed: {e}")
        return []

# -----------------------------
# TF-IDF Baseline (dataset-wide)
# -----------------------------
@st.cache_data
def tfidf_aspects(corpus):
    try:
        tfidf = TfidfVectorizer(stop_words="english", max_features=1000)
        X = tfidf.fit_transform(corpus)
        return tfidf.get_feature_names_out()
    except Exception as e:
        st.error(f"TF-IDF failed: {e}")
        return []

# -----------------------------
# Embedding Baseline (using sentence transformers)
# -----------------------------
@st.cache_resource
def load_sentence_model():
    try:
        model_name = "distilbert-base-uncased"
        sentence_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        sentence_model = AutoModel.from_pretrained(model_name)
        return sentence_tokenizer, sentence_model
    except Exception as e:
        st.error(f"Failed to load sentence model: {e}")
        return None, None

sentence_tokenizer, sentence_model = load_sentence_model()

def get_sentence_embedding(text):
    try:
        if sentence_tokenizer is None or sentence_model is None:
            return torch.zeros(768)  
        
        inputs = sentence_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = sentence_model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze()
    except Exception as e:
        st.error(f"Embedding generation failed: {e}")
        return torch.zeros(768)

def find_similar_aspects(word, corpus, topn=5):
    try:
        if sentence_tokenizer is None or sentence_model is None:
            return [("model_not_loaded", 0.0)]
        
        target_vec = get_sentence_embedding(word)
        sims = []
        all_terms = list(set(" ".join(corpus).split()))[:100]  
        
        for term in all_terms:
            if len(term) > 2:  
                vec = get_sentence_embedding(term)
                sim = torch.cosine_similarity(target_vec, vec, dim=0).item()
                sims.append((term, sim))
        
        sims = sorted(sims, key=lambda x: x[1], reverse=True)
        return sims[:topn]
    except Exception as e:
        st.error(f"Similarity search failed: {e}")
        return []

# -----------------------------
# Pretrained ABSA sentiment prediction
# -----------------------------
def absa_sentiment(aspect, review):
    try:
        text = f"{aspect} [SEP] {review}"
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        
        sentiment = label_map[probs.argmax()]
        prob_dict = {label_map[i]: float(probs[i]) for i in range(len(probs))}
        return sentiment, prob_dict
    except Exception as e:
        st.error(f"Sentiment prediction failed: {e}")
        return "neutral", {"negative": 0.33, "neutral": 0.34, "positive": 0.33}

# -----------------------------
# Visualization
# -----------------------------
def visualize_aspect_sentiments(results):
    try:
        df_viz = pd.DataFrame(results)

        if df_viz.empty:
            st.warning(" No aspects found for visualization.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        sentiment_counts = df_viz['sentiment'].value_counts()
        ax1.bar(sentiment_counts.index, sentiment_counts.values, color=['red', 'gray', 'green'])
        ax1.set_title('Sentiment Distribution')
        ax1.set_ylabel('Count')
        
        if len(df_viz) > 1:
            pivot = df_viz.pivot_table(index="aspect", columns="sentiment", aggfunc=len, fill_value=0)
            sns.heatmap(pivot, annot=True, cmap="RdYlGn", ax=ax2)
            ax2.set_title('Aspect-Sentiment Heatmap')
        else:
            ax2.text(0.5, 0.5, 'Not enough data\nfor heatmap', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Aspect-Sentiment Heatmap')
        
        plt.tight_layout()
        st.pyplot(fig)

        if len(results) > 1:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            G = nx.Graph()
            for row in results:
                G.add_edge(row["aspect"][:15], row["sentiment"])  
            
            pos = nx.spring_layout(G)
            nx.draw(G, pos, with_labels=True, node_color="lightblue", 
                   font_size=8, node_size=1000, ax=ax2)
            ax2.set_title('Aspect-Sentiment Network')
            st.pyplot(fig2)
            
    except Exception as e:
        st.error(f"Visualization failed: {e}")

# -----------------------------
# STREAMLIT APP
# -----------------------------
st.title(" Aspect-Based Sentiment Analysis (Restaurant Reviews)")
st.markdown("This app extracts **aspects** from a customer review and predicts their **sentiment polarity**.")

sample_reviews = [
    "The service was excellent but the food was average.",
    "Great pizza and friendly staff, but the ambience was noisy.",
    "Amazing atmosphere and delicious meals, highly recommended!",
    "Terrible food quality and slow service, won't come back.",
    "The price was reasonable but the portion size was small."
]

selected_sample = st.selectbox("Or choose a sample review:", [""] + sample_reviews)

review = st.text_area(" Enter a customer review:", selected_sample if selected_sample else "The service was excellent but the food was average.")

if st.button("Analyze Review"):
    if review.strip():
        with st.spinner("Analyzing review..."):
            hmm_aspects, hmm_opinions = hmm_extract_aspects_opinions(review)
            st.subheader("🔹 Baseline Results")
            st.write("**[HMM POS]** Aspects:", hmm_aspects[:10], " | Opinions:", hmm_opinions[:10])

            ner_aspects = extract_custom_ner(review)
            st.write("**[Custom NER]** Aspects:", ner_aspects)

            spacy_aspects = extract_aspects_spacy(review)
            st.write("**[SpaCy Noun Chunks]** Aspects:", spacy_aspects[:10])

            tfidf_features = tfidf_aspects(corpus)
            if len(tfidf_features) > 0:
                st.write("**[TF-IDF] Top Features:**", list(tfidf_features[:20]))

            try:
                similar_words = find_similar_aspects("service", corpus, topn=5)
                if similar_words:
                    st.write("**[Transformer Embeddings] Similar to 'service':**", similar_words)
            except Exception as e:
                st.write(" Similarity search not available")
    else:
        st.warning(" Please enter a review to analyze.")

st.markdown("---")
st.markdown("**Note:** This app uses various NLP techniques to extract aspects and predict sentiment. Results may vary based on model availability and review complexity.")
