# RAG 2.0

🧠 **Advanced AI-Powered Document Intelligence System**

A sophisticated Retrieval Augmented Generation (RAG) system built with Gradio that enables intelligent document analysis and natural language querying. Upload any document and ask questions to get precise, context-aware answers powered by cutting-edge AI.

## 🎯 Overview

RAG 2.0 is the core intelligence engine that processes documents and answers user queries through advanced AI techniques. It combines document parsing, vector embeddings, semantic search, and large language models to provide accurate, contextual responses from uploaded documents.

## ⚡ Key Features

- **🤖 Advanced RAG Pipeline**: State-of-the-art retrieval and generation
- **📄 Multi-format Support**: PDF, DOCX, XLSX, TXT, CSV processing
- **🔍 Semantic Search**: Vector-based document retrieval
- **💡 Context-Aware Answers**: Precise responses with source references
- **🌐 RESTful API**: Easy integration with frontend applications
- **⚙️ Gradio Interface**: Built-in web UI for testing and development
- **🚀 Production Ready**: Scalable architecture for real-world deployment

## 🏗️ System Architecture

```
Document Upload
    ↓
Text Extraction & Chunking
    ↓
Vector Embeddings Generation
    ↓
Vector Database Storage
    ↓
User Query → Semantic Search → Context Retrieval → LLM Generation → Response
```

### Integration with Frontend

```
Frontend-RAG (Web UI)
    ↓ HTTP API Calls
RAG 2.0 (This System)
    ↓ AI Processing
Intelligent Document Responses
```

## 🛠️ Technology Stack

- **Framework**: Gradio
- **AI/ML**: Transformers, Sentence Transformers, LangChain
- **Vector Database**: FAISS / ChromaDB
- **Document Processing**: PyPDF2, python-docx, pandas
- **Language Model**: OpenAI GPT / Hugging Face Models
- **API**: FastAPI integration with Gradio

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip or conda package manager
```

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/[your-username]/RAG-2.0.git
   cd RAG-2.0
   ```

2. **Create virtual environment**
   ```bash
   python -m venv rag_env
   source rag_env/bin/activate  # On Windows: rag_env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Create .env file
   echo "OPENAI_API_KEY=your_openai_key" > .env
   echo "HUGGINGFACE_API_KEY=your_hf_key" >> .env
   ```

5. **Run the system**
   ```bash
   python app.py
   ```

6. **Access the system**
   - Gradio Interface: `http://localhost:7860`
   - API Documentation: `http://localhost:7860/docs`

## 📁 Project Structure

```
RAG-2.0/
├── app.py                 # Main Gradio application
│   ├── document_processor   # Functions for document parsing & chunking
│   ├── embeddings           # Functions for generating vector embeddings
│   ├── retriever            # Functions for semantic search & retrieval
│   └── generator            # Functions for LLM response generation
├── utils (inside app.py)    # File handling & vector DB helper functions
├── config (inside app.py)   # Configuration settings & environment loading
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
└── README.md                # Project documentation

```

## 🔧 Configuration

### Model Configuration
Edit `config/settings.py` to customize:

```python
# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Language Model
LLM_MODEL = "gpt-3.5-turbo"  # or "gpt-4"

# Vector Database
VECTOR_DB = "faiss"  # or "chromadb"

# Chunk Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
```

### API Endpoints

- **POST** `/upload` - Upload and process documents
- **POST** `/query` - Submit questions for processing
- **GET** `/status` - Check processing status
- **GET** `/health` - System health check
- **DELETE** `/clear` - Clear document index

## 🎮 Usage

### Via Gradio Interface
1. Open `http://localhost:7860`
2. Upload your document
3. Wait for processing completion
4. Ask questions in natural language
5. Get intelligent answers with source references

### Via API (for Frontend Integration)
```python
import requests

# Upload document
files = {'file': open('document.pdf', 'rb')}
response = requests.post('http://localhost:7860/upload', files=files)

# Query document
query = {'question': 'What are the main conclusions?'}
response = requests.post('http://localhost:7860/query', json=query)
```

## 🔗 Frontend Integration

This backend is designed to work seamlessly with the **Frontend-RAG** web interface:

👉 **Frontend Repository**: [Frontend-RAG](https://github.com/KrishnaNaicker/Rapidoc)

The frontend provides a modern, user-friendly interface while this backend handles all AI processing and document intelligence.

## 🚀 Deployment

### Local Development
```bash
python app.py
```

### Production Deployment
```bash
# Using Gunicorn
gunicorn app:app --bind 0.0.0.0:7860

# Using Docker
docker build -t rag-2.0 .
docker run -p 7860:7860 rag-2.0
```

### Environment Variables
```bash
OPENAI_API_KEY=your_openai_api_key
HUGGINGFACE_API_KEY=your_huggingface_key
MODEL_NAME=gpt-3.5-turbo
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## 🔧 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Check internet connection
   - Verify API keys are set correctly
   - Ensure sufficient disk space for model downloads

2. **Memory Issues**
   - Reduce chunk size in config
   - Use smaller embedding models
   - Limit concurrent processing

3. **API Connection Issues**
   - Verify backend is running on correct port
   - Check firewall settings
   - Ensure CORS is properly configured

## 🤝 Contributing

This is a personal project by **Krishna Naicker**. While it's open for learning and inspiration, please feel free to fork and create your own versions!

## 📝 TODO

- [ ] Add support for more document formats
- [ ] Implement document comparison features
- [ ] Add conversation memory
- [ ] Optimize for larger documents
- [ ] Add batch processing capabilities

## 📄 License

MIT License - Feel free to learn from and adapt this code for your own projects.

## 👨‍💻 Developer

**Built with AI Document Intelligence • Developed by Krishna Naicker**

---

**Need the Frontend?** Check out [Frontend-RAG](https://github.com/KrishnaNaicker/Rapidoc) for the complete user interface that connects to this backend system.