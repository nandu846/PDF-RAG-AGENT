import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_qdrant import QdrantVectorStore

# Load API Key
load_dotenv()

# Streamlit Config
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG Chatbot")

# Embeddings (LOCAL - NO QUOTA)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

# Process PDF
if uploaded_file:

    st.success("PDF Uploaded Successfully")

    if st.button("Process PDF"):
        st.write("PROCESS STARTED")

        # Save PDF
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Load PDF
        loader = PyPDFLoader(uploaded_file.name)
        pages = loader.load()

        st.write("Pages:", len(pages))

        # Split PDF
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(pages)

        st.write("Chunks:", len(chunks))

        # Store in Qdrant
        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            url="http://localhost:6333",
            collection_name="pdf_collection_v2"
        )

        st.success("Stored in Qdrant")

# Ask Question
query = st.text_input("Ask a Question from PDF")

if query:

    retriever = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name="pdf_collection_v2",
        url="http://localhost:6333"
    )

    docs = retriever.similarity_search(
        query=query,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a helpful assistant.

Answer the question only from the context below.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(response.content)

    with st.expander("Retrieved Chunks"):
        for i, doc in enumerate(docs, start=1):
            st.write(f"Chunk {i}")
            st.write(doc.page_content)
            st.divider()