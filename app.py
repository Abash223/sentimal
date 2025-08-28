
import os
import io
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Import your embedding model
from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def get_embedding(self, text):
        return self.model.encode(text).tolist()  # convert to list if needed

# Dummy placeholders (replace with your real implementations)
class DummySentimentModel:
    def score(self, text):
        return {"text": text, "sentiment": "positive", "confidence": 0.87}

class DummyIndex:
    def __init__(self):
        self.ready = True
        self.corpus = [
            "Covid vaccine causes mild soreness.",
            "Adverse side effects are rare.",
            "Covid vaccine prevents severe illness.",
        ]

    def is_ready(self):
        return self.ready

    def get_embeddings(self):
        # Random embeddings just for plotting
        return np.random.rand(len(self.corpus), 2)

class DummyClusterer:
    def cluster(self, embeddings, n_clusters=5):
        labels = np.random.randint(0, n_clusters, len(embeddings))
        coords = embeddings
        return labels, coords

class DummySearcher:
    def __init__(self, corpus):
        self.corpus = corpus

    def search(self, query, top_k=5):
        return [(score, i) for i, score in enumerate(self.corpus[:top_k])]

class DummyKeyword:
    def search(self, query, top_k=5):
        return [(score, i) for i, score in enumerate(self.corpus[:top_k])]

# Instantiate stubs
sent_model = DummySentimentModel()
index = DummyIndex()
clusterer = DummyClusterer()
searcher = DummySearcher(index.corpus)
keyword = DummySearcher(index.corpus)

# ---- Streamlit UI ----
st.title("Semantic Analysis Dashboard")

# Tabs
sentiment_tab, cluster_tab, eval_tab = st.tabs(["Sentiment", "Clustering", "Evaluation"])

# --- Sentiment Analysis ---
with sentiment_tab:
    st.subheader("Context-Aware Sentiment (VADER)")
    s_inp = st.text_area("Enter text", "I hardly dislike it — actually, it's not bad at all!")

    if st.button("Analyze Sentiment"):
        r = sent_model.score(s_inp)
        st.json(r)

# --- Topic Discovery / Clustering ---
with cluster_tab:
    st.subheader("Topic Discovery / Clustering")

    if not index.is_ready():
        st.info("Load data and build the index first.")
    else:
        n_clusters = st.slider("Number of clusters", 2, 12, 5)
        embs = index.get_embeddings()
        labels, coords = clusterer.cluster(embs, n_clusters=n_clusters)

        df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "cluster": labels})
        fig, ax = plt.subplots()
        scatter = ax.scatter(df["x"], df["y"], c=df["cluster"], s=30)
        ax.set_xlabel("dim-1")
        ax.set_ylabel("dim-2")
        ax.set_title("Clusters (2D embedding)")
        st.pyplot(fig)

# --- Retrieval Evaluation ---
with eval_tab:
    st.subheader("Retrieval Evaluation: Semantic vs. BM25")
    st.caption("Provide a few query→relevant doc pairs to compute Precision@K and nDCG@K.")

    example = {
        "query": "covid vaccine side effects",
        "relevant_contains": ["adverse", "side effect", "soreness"],
    }
    st.json(example)

    k = st.slider("K", 1, 20, 5)

    if st.button("Run Evaluation"):
        if not index.is_ready():
            st.warning("Please build the index first.")
        else:
            q = example["query"]
            rel_terms = example["relevant_contains"]

            sem_res = searcher.search(q, top_k=k)
            bm25_res = keyword.search(q, top_k=k)

            def precision_at_k(results, corpus):
                hits = 0
                for _, idx in results:
                    text = corpus[idx].lower()
                    if any(term in text for term in rel_terms):
                        hits += 1
                return hits / len(results) if results else 0.0

            p_sem = precision_at_k(sem_res, searcher.corpus)
            p_bm25 = precision_at_k(bm25_res, keyword.corpus)

            st.write("Precision@K (Semantic):", p_sem)
            st.write("Precision@K (BM25):", p_bm25)
