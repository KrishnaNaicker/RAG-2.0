import os
import requests
from io import BytesIO
import logging
from typing import List, Optional, Dict, Any, Tuple
import json
import re
import time
import asyncio
import pandas as pd
import docx
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from dotenv import load_dotenv
load_dotenv()

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
import faiss
import fitz
from groq import Groq
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Multiple Groq API keys for load balancing
GROQ_API_KEYS = [
    os.getenv("GROQ_API_KEY"),
    os.getenv("GROQ_API_KEY_2"),
    os.getenv("GROQ_API_KEY_3"),
]
GROQ_API_KEYS = [key for key in GROQ_API_KEYS if key]

class LightningAPIManager:
    def __init__(self, api_keys: List[str]):
        self.api_keys = api_keys
        self.clients = [Groq(api_key=key) for key in api_keys]
        self.current_index = 0
        self.failed_clients = set()
        self.reset_time = {}
    
    async def get_client_fast(self):
        current_time = time.time()
        for idx in list(self.failed_clients):
            if current_time - self.reset_time.get(idx, 0) > 30:
                self.failed_clients.discard(idx)
        
        for _ in range(len(self.clients)):
            if self.current_index not in self.failed_clients:
                client = self.clients[self.current_index]
                self.current_index = (self.current_index + 1) % len(self.clients)
                return client
            self.current_index = (self.current_index + 1) % len(self.clients)
        
        return self.clients[0]
    
    def mark_failed(self, client_idx: int):
        self.failed_clients.add(client_idx)
        self.reset_time[client_idx] = time.time()

class DocumentChunk:
    def __init__(self, content: str, page_num: int, chunk_id: str, 
                 importance_score: float = 0.0):
        self.content = content
        self.page_num = page_num
        self.chunk_id = chunk_id
        self.importance_score = importance_score
        self.embedding = None

class LightningRAGSystem:
    def __init__(self):
        logger.info("Initializing Lightning-Fast RAG System...")
        
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_model.max_seq_length = 256
        
        self.stop_words = set(stopwords.words('english'))
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None
        self.document_cache = {}
        
        self.api_manager = LightningAPIManager(GROQ_API_KEYS)
        
        self.important_patterns = re.compile(
            r'(Section\s+[A-Z0-9]+\.?|Chapter\s+\d+|Article\s+\d+|'
            r'Definition\s*:|means\b|shall\b|must\b|required\b|'
            r'Act\s+\d+|Rule\s+\d+|constitution|amendment)', 
            re.IGNORECASE
        )
        
        self.processing_cache = {}
        self._warmup_models()

    def _warmup_models(self):
        try:
            dummy_text = ["This is a test sentence for warming up the model."]
            self.embedding_model.encode(dummy_text, show_progress_bar=False)
            logger.info("Models warmed up successfully")
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")

    def extract_lightning_fast(self, file_path: str) -> List[Dict[str, Any]]:
        cache_key = f"doc_{hashlib.md5(file_path.encode()).hexdigest()[:12]}"
        if cache_key in self.document_cache:
            return self.document_cache[cache_key]
        
        try:
            extension = file_path.lower().split('.')[-1]
            
            with open(file_path, 'rb') as f:
                file_data = BytesIO(f.read())
            
            if extension == 'pdf':
                pages = self._extract_pdf_lightning(file_data)
            elif extension in ('docx', 'doc'):
                pages = self._extract_docx_fast(file_data)
            elif extension in ('xlsx', 'xls'):
                pages = self._extract_excel_fast(file_data)
            elif extension == 'txt':
                pages = self._extract_text_fast(file_path)
            elif extension == 'csv':
                pages = self._extract_csv_fast(file_path)
            else:
                raise ValueError(f"Unsupported file type: {extension}")
            
            self.document_cache[cache_key] = pages
            logger.info(f"Lightning extracted {len(pages)} pages")
            return pages
            
        except Exception as e:
            logger.error(f"Extraction error: {e}")
            raise ValueError(f"Extraction failed: {str(e)}")

    def _extract_pdf_lightning(self, file_data: BytesIO) -> List[Dict[str, Any]]:
        doc = fitz.open(stream=file_data, filetype="pdf")
        pages = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            if text.strip() and len(text) > 30:
                cleaned_text = ' '.join(text.split())
                if len(cleaned_text) > 50:
                    pages.append({
                        'page_num': page_num + 1,
                        'content': cleaned_text[:2000]
                    })
        
        doc.close()
        return pages

    def _extract_docx_fast(self, file_data: BytesIO) -> List[Dict[str, Any]]:
        try:
            doc = docx.Document(file_data)
            pages = []
            current_content = []
            
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    current_content.append(text)
                    if len(current_content) >= 20:
                        combined = " ".join(current_content)[:1500]
                        if len(combined) > 100:
                            pages.append({
                                'page_num': len(pages) + 1,
                                'content': combined
                            })
                        current_content = []
            
            if current_content:
                combined = " ".join(current_content)[:1500]
                if len(combined) > 100:
                    pages.append({
                        'page_num': len(pages) + 1,
                        'content': combined
                    })
            
            return pages
        except Exception as e:
            logger.error(f"DOCX extraction error: {e}")
            return []

    def _extract_excel_fast(self, file_data: BytesIO) -> List[Dict[str, Any]]:
        try:
            sheets_dict = pd.read_excel(file_data, sheet_name=None, nrows=100)
            pages = []
            
            for sheet_name, df in sheets_dict.items():
                text_content = []
                text_content.append(" ".join([str(col) for col in df.columns]))
                
                for _, row in df.head(50).iterrows():
                    row_text = " ".join([str(val) for val in row.values if pd.notna(val)])
                    if row_text.strip():
                        text_content.append(row_text)
                
                combined_text = " ".join(text_content)[:1500]
                if len(combined_text) > 50:
                    pages.append({
                        'page_num': len(pages) + 1,
                        'content': combined_text
                    })
            
            return pages
        except Exception as e:
            logger.error(f"Excel extraction error: {e}")
            return []

    def _extract_text_fast(self, file_path: str) -> List[Dict[str, Any]]:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read().strip()
            if len(text) > 50:
                return [{
                    'page_num': 1,
                    'content': text[:2000]
                }]
            return []
        except Exception as e:
            logger.error(f"Text extraction error: {e}")
            return []

    def _extract_csv_fast(self, file_path: str) -> List[Dict[str, Any]]:
        try:
            df = pd.read_csv(file_path, nrows=100)
            text_content = [" ".join([str(col) for col in df.columns])]
            for _, row in df.iterrows():
                row_text = " ".join([str(val) for val in row.values if pd.notna(val)])
                if row_text.strip():
                    text_content.append(row_text)
            combined_text = " ".join(text_content)[:1500]
            if len(combined_text) > 50:
                return [{
                    'page_num': 1,
                    'content': combined_text
                }]
            return []
        except Exception as e:
            logger.error(f"CSV extraction error: {e}")
            return []

    def create_lightning_chunks(self, pages: List[Dict[str, Any]]) -> List[DocumentChunk]:
        all_chunks = []
        chunk_id = 0
        
        for page in pages:
            content = page['content']
            page_num = page['page_num']
            
            sentences = sent_tokenize(content)
            current_chunk = []
            current_length = 0
            max_chunk_size = 300
            
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                sentence_len = len(sentence)
                
                importance = 0.5
                if self.important_patterns.search(sentence):
                    importance = 0.9
                
                if current_length + sentence_len > max_chunk_size and current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    chunk = DocumentChunk(
                        content=chunk_text,
                        page_num=page_num,
                        chunk_id=f"c_{chunk_id}",
                        importance_score=importance
                    )
                    all_chunks.append(chunk)
                    chunk_id += 1
                    current_chunk = [sentence]
                    current_length = sentence_len
                else:
                    current_chunk.append(sentence)
                    current_length += sentence_len
            
            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunk = DocumentChunk(
                    content=chunk_text,
                    page_num=page_num,
                    chunk_id=f"c_{chunk_id}",
                    importance_score=0.5
                )
                all_chunks.append(chunk)
                chunk_id += 1
        
        logger.info(f"Created {len(all_chunks)} lightning chunks")
        return all_chunks

    def build_lightning_index(self, chunks: List[DocumentChunk]):
        if not chunks:
            raise ValueError("No chunks to index")
        
        texts = [chunk.content for chunk in chunks]
        
        logger.info("Creating embeddings with maximum speed...")
        embeddings = self.embedding_model.encode(
            texts, 
            batch_size=128,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device='cpu'
        )
        
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings.astype('float32'))
        
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = index
        
        logger.info(f"Built lightning index with {len(chunks)} chunks")

    def retrieve_lightning_fast(self, query: str, top_k: int = 8) -> List[DocumentChunk]:
        if not self.chunks or self.faiss_index is None:
            return []
        
        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True)
        
        search_k = min(top_k * 2, len(self.chunks), 20)
        scores, indices = self.faiss_index.search(
            query_embedding.astype('float32'), 
            search_k
        )
        
        candidates = []
        query_lower = query.lower()
        
        for idx, score in zip(indices[0], scores[0]):
            if idx >= len(self.chunks):
                continue
            
            chunk = self.chunks[idx]
            final_score = float(score)
            
            if any(word in chunk.content.lower() for word in query_lower.split() if len(word) > 3):
                final_score += 0.1
            
            final_score += chunk.importance_score * 0.05
            
            candidates.append((chunk, final_score))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [chunk for chunk, _ in candidates[:top_k]]

    async def generate_lightning_response(self, question: str, context_chunks: List[DocumentChunk]) -> str:
        if not context_chunks:
            return "No relevant information found."
        
        top_chunks = context_chunks[:4]
        
        context_parts = []
        for i, chunk in enumerate(top_chunks):
            content = chunk.content[:200] if len(chunk.content) > 200 else chunk.content
            context_parts.append(f"[{i+1}] {content}")
        
        context = "\n".join(context_parts)
        # Strict Prompting
        prompt = f"""Context: {context}
Question: {question}
Answer adaptively:
- If the question asks for a short fact (e.g., who, what, when), respond in 1-2 sentences.
- If it needs details or explanation, provide a concise paragraph.
- If it suits bullet points (e.g., lists, steps), use bullets.
- Be precise, use only the context, no extra info.
Answer:"""

        try:
            client = await self.api_manager.get_client_fast()
            
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=150,
                top_p=1.0,
                stream=False
            )
            
            answer = response.choices[0].message.content.strip()
            
            answer = ' '.join(answer.split())
            if answer.startswith('"') and answer.endswith('"'):
                answer = answer[1:-1]
            
            prefixes = ['Answer:', 'Based on', 'According to']
            for prefix in prefixes:
                if answer.startswith(prefix):
                    answer = answer[len(prefix):].strip()
                    break
            
            return answer if answer else "Information not available."
            
        except Exception as e:
            logger.error(f"API error: {e}")
            if top_chunks:
                sentences = sent_tokenize(top_chunks[0].content)
                if sentences:
                    return sentences[0][:100] + "..."
            return "Unable to retrieve information."

    async def run_lightning_fast(self, file_path: str, questions: List[str]) -> List[str]:
        start_time = time.time()
        
        try:
            cache_key = f"proc_{hashlib.md5(file_path.encode()).hexdigest()[:8]}"
            
            if cache_key not in self.processing_cache:
                logger.info("Lightning processing document...")
                pages = self.extract_lightning_fast(file_path)
                chunks = self.create_lightning_chunks(pages)
                
                if not chunks:
                    return ["No content found."] * len(questions)
                
                self.build_lightning_index(chunks)
                self.processing_cache[cache_key] = True
                
                processing_time = time.time() - start_time
                logger.info(f"Document processed in {processing_time:.2f}s")
            
            async def process_single_question(question: str) -> str:
                relevant_chunks = self.retrieve_lightning_fast(question, top_k=6)
                return await self.generate_lightning_response(question, relevant_chunks)
            
            tasks = [process_single_question(q) for q in questions]
            answers = await asyncio.gather(*tasks, return_exceptions=True)
            
            final_answers = []
            for answer in answers:
                if isinstance(answer, Exception):
                    final_answers.append("Processing error occurred.")
                else:
                    final_answers.append(answer)
            
            total_time = time.time() - start_time
            logger.info(f"Lightning total time: {total_time:.2f}s for {len(questions)} questions")
            
            return final_answers
            
        except Exception as e:
            logger.error(f"Lightning system error: {e}")
            return ["System error occurred."] * len(questions)

# Initialize lightning system
rag_system = LightningRAGSystem()

import gradio as gr
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tempfile
import shutil

# Create FastAPI app for API endpoints
app = FastAPI()

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/query")
async def api_query(file: UploadFile = File(...), question: str = Form(...)):
    """API endpoint for external frontend integration"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            temp_file_path = tmp_file.name
        
        try:
            # Process the query
            answers = await rag_system.run_lightning_fast(temp_file_path, [question])
            return JSONResponse({"answer": answers[0], "status": "success"})
        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)
            
    except Exception as e:
        logger.error(f"API query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Gradio interface function - FIXED: No generator, returns string directly
def process_query(file, question):
    """Process query for Gradio interface - returns final answer only"""
    if not file:
        return "Please upload a document first."
    if not question:
        return "Please enter a question."
    
    try:
        # Use the file path directly
        file_path = file.name
        
        # Run synchronously for Gradio
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            answers = loop.run_until_complete(rag_system.run_lightning_fast(file_path, [question]))
            return answers[0]  # Return just the answer, no processing messages
        finally:
            loop.close()
            
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        return f"Error: {str(e)}"

# Gradio Interface - SIMPLIFIED
theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="gray",
    neutral_hue="slate"
)

with gr.Blocks(title="Lightning RAG Query System", theme=theme) as demo:
    gr.Markdown("# Lightning-Fast RAG Query System")
    gr.Markdown("Upload a document and ask questions for instant answers.")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Upload Document", file_types=[".pdf", ".docx", ".doc", ".xlsx", ".xls", ".txt", ".csv"])
            question_input = gr.Textbox(label="Ask a Question", placeholder="What is this document about?")
            submit_btn = gr.Button("Submit", variant="primary")
        
        with gr.Column():
            output = gr.Textbox(label="Answer", lines=10, show_copy_button=True)
    
    gr.Examples(
        examples=[
            ["What is this document about?"],
            ["What are the key points?"],
            ["Who are the stakeholders?"],
            ["What are the requirements?"]
        ],
        inputs=[question_input]
    )
    
    submit_btn.click(process_query, inputs=[file_input, question_input], outputs=output)
    question_input.submit(process_query, inputs=[file_input, question_input], outputs=output)

# Mount FastAPI app with Gradio
demo_app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    # Run with both FastAPI and Gradio
    uvicorn.run(demo_app, host="0.0.0.0", port=7860)