import os
import tempfile
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(page_title="CampusIQ", page_icon="")
st.title("CampusIQ AI Knowledge Assistant")
st.caption("Ask questions from your college documents")

# Initialize embedding model
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = get_embeddings()

# Initialize language model
api_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("GROQ_MODEL")

if not api_key or not model_name:
    st.error("Configure GROQ_API_KEY and GROQ_MODEL in .env")
    st.stop()

llm = ChatGroq(model=model_name, api_key=api_key, temperature=0)

# Document processing
def load_document(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        path = temp.name
        temp.write(uploaded_file.getvalue())

    try:
        if suffix == ".pdf":
            docs = PyPDFLoader(path).load()
        elif suffix == ".txt":
            docs = TextLoader(path, encoding="utf-8").load()
        elif suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path)
            docs = [
                Document(
                    page_content=df.to_string(index=False),
                    metadata={"source": uploaded_file.name}
                )
            ]
        elif suffix == ".csv":
            df = pd.read_csv(path)
            docs = [
                Document(
                    page_content=df.to_string(index=False),
                    metadata={"source": uploaded_file.name}
                )
            ]
        else:
            raise ValueError("Unsupported file format")

        # Preserve source filename in metadata
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
        return docs
    finally:
        os.remove(path)

# Upload interface
uploaded_files = st.file_uploader(
    "Upload PDF, TXT, CSV or Excel documents",
    type=["pdf", "txt", "csv", "xlsx", "xls"],
    accept_multiple_files=True
)

if st.button("Process Documents"):
    if not uploaded_files:
        st.warning("Please upload documents first.")
    else:
        all_docs = []
        with st.spinner("Reading documents..."):
            for file in uploaded_files:
                all_docs.extend(load_document(file))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        chunks = splitter.split_documents(all_docs)

        if not chunks:
            st.error("No text content found.")
            st.stop()

        with st.spinner("Creating embeddings and indexing..."):
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name="campusiq"
            )
            st.session_state.vectorstore = vectorstore

        st.success(f"Indexed {len(all_docs)} document pages/records into {len(chunks)} chunks.")

# Question and answer
st.divider()
st.subheader("Ask your documents")
question = st.text_input("Enter your question")

if st.button("Get Answer"):
    if "vectorstore" not in st.session_state:
        st.warning("Please process documents first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching knowledge base..."):
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 3}
            )
            results = retriever.invoke(question)

        if not results:
            st.warning("No relevant documents found.")
        else:
            context = "\n\n".join(
                [
                    f"Source: {doc.metadata.get('source', 'Unknown')}\n"
                    f"Page: {doc.metadata.get('page', 'N/A')}\n"
                    f"Content: {doc.page_content}"
                    for doc in results
                ]
            )

            prompt = f"""
You are CampusIQ, a college knowledge assistant.
Answer using only the supplied document context.
Do not invent facts.
If the context does not contain the answer,
say that sufficient information is not available.
Cite the source filename and page where possible.

CONTEXT:
{context}

QUESTION:
{question}
"""

            response = llm.invoke(prompt)
            st.markdown("### AI Answer")
            st.write(response.content)

            with st.expander("View retrieved source passages"):
                for i, doc in enumerate(results, 1):
                    st.markdown(f"**Source passage {i}**")
                    st.caption(
                        f"File: {doc.metadata.get('source', 'Unknown')} | "
                        f"Page: {doc.metadata.get('page', 'N/A')}"
                    )
                    st.write(doc.page_content)
