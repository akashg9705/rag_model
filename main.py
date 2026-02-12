import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

# -----------------------------
# Load Models
# -----------------------------

@st.cache_resource
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return tokenizer, model

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

tokenizer, llm_model = load_llm()
embedder = load_embedder()

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📚 Beginner RAG System")

uploaded_file = st.file_uploader("Upload a .txt file", type=["txt","pdf"])

if uploaded_file:
    text = uploaded_file.read().decode("utf-8")

    # -----------------------------
    # Chunking
    # -----------------------------
    chunks = text.split("\n\n")

    # -----------------------------
    # Create Embeddings
    # -----------------------------
    embeddings = embedder.encode(chunks)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    st.success("Document processed and stored!")

    question = st.text_input("Ask a question from the document")

    if question:
        # Embed question
        question_embedding = embedder.encode([question])

        # Search
        k = 3
        distances, indices = index.search(np.array(question_embedding), k)

        context = ""
        for idx in indices[0]:
            context += chunks[idx] + "\n"

        # -----------------------------
        # Prompt to LLM
        # -----------------------------
        prompt = f"""
        Answer the question based only on the context below.

        Context:
        {context}

        Question:
        {question}
        """

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = llm_model.generate(**inputs, max_new_tokens=150)

        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        st.subheader("Answer:")
        st.write(answer)
