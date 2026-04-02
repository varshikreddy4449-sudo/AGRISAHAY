"""
FAISS Vector Database & Embedding Model
"""
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
import torch


@st.cache_resource
def load_embedding_model():
    """Load sentence transformer model with proper device handling"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    return model


@st.cache_resource
def create_faiss_index(documents_tuple):
    """Create and cache FAISS index from documents"""
    # Convert tuple to list for processing
    documents = list(documents_tuple)
    embed_model = load_embedding_model()
    doc_embeddings = embed_model.encode(documents)
    dimension = doc_embeddings.shape[1]
    
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(doc_embeddings))
    
    return index, embed_model, documents


def search_documents(query, index, documents, embed_model, top_k=2):
    """Search FAISS index for relevant documents"""
    query_embedding = embed_model.encode([query])
    D, I = index.search(np.array(query_embedding), k=top_k)
    retrieved_docs = [documents[i] for i in I[0]]
    context = "\n".join(retrieved_docs)
    return context, retrieved_docs
