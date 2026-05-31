import os
import tempfile
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv

# Load credentials
load_dotenv()

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import PyPDFLoader

# ==========================================
# 1. CORE PIPELINE INITIALIZATION
# ==========================================
GOOGLE_API_KEY_PRESENT = bool(os.getenv("GOOGLE_API_KEY")) and os.getenv("GOOGLE_API_KEY") != "your_google_api_key_here"

if GOOGLE_API_KEY_PRESENT:
    # Initialize standard Google Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # Initialize standard Google Chat Model (Gemini 2.5 Flash)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
else:
    embeddings = None
    llm = None

# Global In-Memory Vector Store
# Holds indexed document chunks during the application lifetime
if embeddings:
    vector_store = InMemoryVectorStore(embeddings)
else:
    vector_store = None

# List to keep track of loaded document names and chunk summaries
indexed_documents: List[Dict[str, Any]] = []

# ==========================================
# 2. DOCUMENT LOADING & SPLITTING
# ==========================================
def process_uploaded_file(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Saves uploaded file bytes to a temporary location, parses content (PDF or TXT),
    splits text recursively into semantically rich chunks, embeds them, and inserts them 
    into the active vector database.
    """
    if not GOOGLE_API_KEY_PRESENT or vector_store is None:
        raise ValueError("Google API Key missing or vector store not initialized.")

    suffix = os.path.splitext(filename)[1].lower()
    
    # Save uploaded bytes to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        documents: List[Document] = []
        
        # 1. Load document text based on file format extension
        if suffix == ".pdf":
            loader = PyPDFLoader(temp_path)
            # PyPDFLoader parses PDF pages, adding page metadata automatically!
            loaded_docs = loader.load()
            for doc in loaded_docs:
                # Retain short original filename in metadata instead of temp path
                doc.metadata["source"] = filename
                documents.append(doc)
        else:
            # Fallback to UTF-8 text loader
            with open(temp_path, "r", encoding="utf-8", errors="replace") as f:
                text_content = f.read()
            documents.append(
                Document(
                    page_content=text_content,
                    metadata={"source": filename, "page": 1}
                )
            )

        # 2. Split document into manageable chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        split_chunks = text_splitter.split_documents(documents)

        # 3. Add chunks semantically into vector store
        vector_store.add_documents(split_chunks)

        # 4. Save metadata summary to display in UI document list
        total_chunks = len(split_chunks)
        doc_summary = {
            "filename": filename,
            "chunks_count": total_chunks,
            "total_chars": sum(len(d.page_content) for d in documents)
        }
        
        # Avoid duplicate listings
        if not any(d["filename"] == filename for d in indexed_documents):
            indexed_documents.append(doc_summary)

        return doc_summary

    finally:
        # Clean up temp file safely
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==========================================
# 3. RETRIEVAL & SEMANTIC Q&A QUERYING
# ==========================================
def query_rag_pipeline(question: str) -> Dict[str, Any]:
    """
    Performs similarity search with relevance scores, retrieves context,
    assembles a customized cited QA prompt, and runs Gemini to get the cited answer.
    """
    if not GOOGLE_API_KEY_PRESENT or vector_store is None or llm is None:
        return {
            "answer": "⚠️ **RAG System Running in Mock Mode**\n\nNo active Google API Key found in `.env` configuration. "
                      "Set your key and upload documents to get semantic citations!",
            "retrieved_chunks": []
        }

    if not indexed_documents:
        return {
            "answer": "ℹ️ **No Documents Indexed Yet**\n\nPlease upload a PDF or text file in the sidebar first, "
                      "then ask questions about it!",
            "retrieved_chunks": []
        }

    # 1. Similarity search retrieving matching chunks and their distance scores
    # Returns List[Tuple[Document, float]]
    matches = vector_store.similarity_search_with_score(question, k=4)

    # 2. Format retrieved chunks for serialization and injection
    context_blocks = []
    ui_chunks = []
    
    for idx, (doc, score) in enumerate(matches):
        page_num = doc.metadata.get("page", 1)
        source_name = doc.metadata.get("source", "Document")
        
        # Safely convert distance score to similarity percentage
        # (lower distance score means better similarity in L2 vector spaces)
        similarity_percentage = round(max(10.0, (1.0 - (score / 2.0)) * 100), 1) if score is not None else 85.0
        
        context_blocks.append(
            f"[Source {idx+1}] File: {source_name} (Page {page_num})\n"
            f"Content: {doc.page_content}\n"
        )
        
        ui_chunks.append({
            "index": idx + 1,
            "source": source_name,
            "page": page_num,
            "content": doc.page_content,
            "score": similarity_percentage
        })

    # Assemble combined context
    context_text = "\n---\n".join(context_blocks)

    # 3. Create RAG System QA Prompt
    system_prompt = (
        "You are an expert Retrieval-Augmented Generation (RAG) assistant.\n"
        "Your task is to answer the user's question accurately and clearly, based ONLY on the provided context chunks below.\n\n"
        "=== RETRIEVED CONTEXT CHUNKS ===\n"
        f"{context_text}\n"
        "================================\n\n"
        "INSTRUCTIONS FOR YOUR ANSWER:\n"
        "- Base your answer solely on facts mentioned in the context blocks. If the context does not contain the answer, say 'I could not find information about that in the uploaded documents.'\n"
        "- Do not make up facts or extrapolate beyond the context.\n"
        "- You MUST explicitly cite your sources in the text. For example, if you state a fact derived from context block 1, append the citation '[Source 1]' at the end of the sentence.\n"
        "- Provide a professional, structured, and markdown-compatible answer with clear formatting."
    )

    from langchain_core.messages import SystemMessage, HumanMessage
    
    # 4. Invoke LLM QA Chain
    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=question)
        ])
        answer = response.content
    except Exception as e:
        answer = f"Error during Gemini QA execution: {str(e)}"

    return {
        "answer": answer,
        "retrieved_chunks": ui_chunks
    }
