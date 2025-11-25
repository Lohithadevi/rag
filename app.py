# import streamlit as st
# from langchain_ollama import ChatOllama, OllamaEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_community.document_loaders import PyPDFLoader

# st.title("📘 Power Grid Annual Report RAG Chatbot")

# # Load model (LLM)
# llm = ChatOllama(model="llama3.1:8b")

# # Load embedding model
# embeddings = OllamaEmbeddings(model="nomic-embed-text")

# # Session state for vector DB
# if "vectordb" not in st.session_state:
#     st.session_state.vectordb = None

# # Upload PDF
# uploaded_file = st.file_uploader("Upload the 300+ pages Power Grid Annual Report PDF", type="pdf")

# # ✅ Process PDF only once
# if uploaded_file is not None and st.session_state.vectordb is None:
#     with open("temp.pdf", "wb") as f:
#         f.write(uploaded_file.read())

#     st.write("📄 Extracting text from PDF...")
#     loader = PyPDFLoader("temp.pdf")
#     pages = loader.load()

#     st.write("✂️ Splitting text into chunks...")
#     splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)
#     docs = splitter.split_documents(pages)

#     st.write("📦 Creating vector database...")
#     vectordb = FAISS.from_documents(docs, embeddings)
#     st.session_state.vectordb = vectordb

#     st.success("PDF processed successfully! Ask anything about Power Grid projects.")

# # User question
# query = st.text_input("Ask a question about Power Grid projects:")

# if query and st.session_state.vectordb:
#     retriever = st.session_state.vectordb.as_retriever()

#     # ✅ Correct method
#     docs = retriever.get_relevant_documents(query)

#     context = "\n\n".join([d.page_content for d in docs])

#     prompt = f"""
#     You are an expert in analysing Power Grid Corporation Annual Reports.
#     Read the following context and answer the user's question clearly.

#     CONTEXT:
#     {context}

#     QUESTION:
#     {query}

#     Answer in simple, clear, factual English.
#     """

#     response = llm.invoke(prompt)
#     st.write("### 📌 Answer:")
#     st.write(response)





import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
import os # Import os for clean up

st.title("📘 Power Grid Annual Report RAG Chatbot")

# Load model (LLM)
llm = ChatOllama(model="llama3.1:8b") # Ensure this model is pulled in Ollama

# Load embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text") # Ensure this model is pulled in Ollama

# Session state for vector DB
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

# Upload PDF
uploaded_file = st.file_uploader("Upload the 300+ pages Power Grid Annual Report PDF", type="pdf")

# ✅ Process PDF only once and check if it's new
if uploaded_file is not None and st.session_state.get("file_name") != uploaded_file.name:
    st.session_state.vectordb = None # Reset DB if a new file is uploaded
    st.session_state.file_name = uploaded_file.name
    
    # Save to a temporary location
    temp_file_path = "temp.pdf"
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.read())

    st.write("📄 Extracting text from PDF...")
    loader = PyPDFLoader(temp_file_path)
    pages = loader.load()

    st.write("✂️ Splitting text into chunks...")
    # OPTIMIZATION 1: Larger chunk size and better separators for annual reports
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, 
        chunk_overlap=200, 
        separators=["\n\n", "\n", ".", " ", ""] 
    )
    docs = splitter.split_documents(pages)

    st.write(f"Created {len(docs)} chunks.")
    st.write("📦 Creating vector database... (This may take a moment)")
    vectordb = FAISS.from_documents(docs, embeddings)
    st.session_state.vectordb = vectordb
    
    # Clean up the temporary file
    os.remove(temp_file_path)

    st.success("PDF processed successfully! Ask anything about Power Grid projects.")

# User question
query = st.text_input("Ask a question about Power Grid projects:")

if query and st.session_state.vectordb:
    
    # OPTIMIZATION 2: Increase 'k' to fetch more relevant documents (e.g., k=8)
    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": 8})

    # Get relevant documents
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    # OPTIMIZATION 3: Detailed prompt for factual extraction and structured output
    prompt = f"""
    You are an expert in analysing Power Grid Corporation Annual Reports. 
    Your task is to extract a list of projects mentioned in the context provided.
    
    **Instructions:**
    1. Only use the information provided in the CONTEXT below. Do not use external knowledge.
    2. List the projects clearly, along with any key details (e.g., status, location, cost) if available in the context.
    3. If a project is not explicitly mentioned, state clearly that the information is not available in the context.

    CONTEXT:
    {context}

    QUESTION:
    {query}

    Answer in a factual, clear, and structured list format.
    """

    st.write("### 🧠 Generating Answer...")
    
    try:
        response = llm.invoke(prompt)
        st.write("### 📌 Answer:")
        st.write(response)
    except Exception as e:
        # Catch and report any remaining connection/LLM errors
        st.error(f"An error occurred during LLM invocation: {e}. Please ensure Ollama is running and the models are pulled.")