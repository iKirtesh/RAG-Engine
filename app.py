import sys
import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Add root folder to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_engine import (
    process_uploaded_file,
    query_rag_pipeline,
    indexed_documents,
    GOOGLE_API_KEY_PRESENT
)

app = Flask(__name__)
# Enable CORS for local cross-port routing
CORS(app)

# ==========================================
# CACHE-CONTROL HEADERS (Force Fresh Reloads)
# ==========================================
@app.after_request
def add_header(response):
    """
    Forces the browser to load the latest index.html templates and assets 
    by completely disabling client-side caching during development.
    """
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# ==========================================
# UI RENDERING ROUTE
# ==========================================
@app.route('/', methods=['GET'])
def index():
    """
    Serves the premium, self-contained RAG Dashboard UI.
    """
    return render_template('index.html')

# ==========================================
# API ROUTER ENDPOINTS
# ==========================================
@app.route('/api/config', methods=['GET'])
def get_config():
    """
    Exposes key configurations and credentials loaded on the backend.
    """
    return jsonify({
        "google_key_present": GOOGLE_API_KEY_PRESENT,
        "mode": "Gemini 2.5 Flash + semantic embeddings" if GOOGLE_API_KEY_PRESENT else "Mock Mode (Simulation)",
        "documents_indexed_count": len(indexed_documents)
    })

@app.route('/api/documents', methods=['GET'])
def get_documents():
    """
    Lists all documents currently parsed, chunked, and semanticized in memory.
    """
    return jsonify({
        "documents": indexed_documents
    })

@app.route('/api/upload', methods=['POST'])
def post_upload():
    """
    Receives PDF or TXT files, parses chunks, and indexes them semantically.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request."}), 400
        
    uploaded_file = request.files['file']
    filename = uploaded_file.filename
    
    if not filename:
        return jsonify({"error": "Selected file has an empty filename."}), 400
        
    try:
        # Read file bytes from memory stream
        file_bytes = uploaded_file.read()
        # Parse, recursive-split, embed, and index
        summary = process_uploaded_file(file_bytes, filename)
        
        return jsonify({
            "message": "File indexed successfully!",
            "document": summary
        })
    except Exception as e:
        return jsonify({"error": f"Failed to index document: {str(e)}"}), 500

@app.route('/api/query', methods=['POST'])
def post_query():
    """
    Receives queries, performs vector searches, and compiles final QA outputs.
    """
    data = request.json or {}
    question = data.get("message", "").strip()
    
    if not question:
        return jsonify({"error": "Question message is required."}), 400
        
    try:
        # Retrieve chunks & run Gemini cited generator
        result = query_rag_pipeline(question)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"RAG Query failed: {str(e)}"}), 500

if __name__ == '__main__':
    # Force standard output UTF-8 encoding
    if sys.platform.startswith("win"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        
    # Launch RAG Server on default Port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
