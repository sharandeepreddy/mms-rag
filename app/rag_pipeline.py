"""
RAG Pipeline for Enhanced Fault Prediction
Handles PDF processing, chunking, embeddings, vector DB, and LLM integration
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib

import numpy as np
from langchain_community.document_loaders import PyPDFLoader  # type: ignore
from langchain_text_splitters import RecursiveCharacterTextSplitter  # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
from langchain_community.vectorstores import FAISS  # type: ignore
from langchain_core.documents import Document  # type: ignore
from groq import Groq  # type: ignore


class RAGPipeline:
    """RAG Pipeline for fault diagnosis enhancement"""
    
    def __init__(
        self, 
        groq_api_key: Optional[str] = None,
        pdf_dir: str = "data/knowledge_base",
        vector_db_path: str = "data/vector_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Initialize RAG pipeline
        
        Args:
            groq_api_key: Groq API key (from env if not provided)
            pdf_dir: Directory containing PDF documents
            vector_db_path: Path to save/load vector database
            embedding_model: HuggingFace embedding model name
        """
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.pdf_dir = Path(pdf_dir)
        self.vector_db_path = Path(vector_db_path)
        self.embedding_model_name = embedding_model
        
        # Initialize Groq client
        if self.groq_api_key:
            self.groq_client = Groq(api_key=self.groq_api_key)
        else:
            self.groq_client = None
            print("[WARNING] Groq API key not found. LLM features will be disabled.")
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Vector store
        self.vector_store = None
        
        # Create directories if they don't exist
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        
    def load_pdf_documents(self) -> List[Document]:
        """Load all PDF documents from the knowledge base directory"""
        documents = []
        pdf_files = list(self.pdf_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"[WARNING] No PDF files found in {self.pdf_dir}")
            return documents
        
        print(f"[INFO] Loading {len(pdf_files)} PDF files...")
        for pdf_file in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_file))
                docs = loader.load()
                documents.extend(docs)
                print(f"[INFO] Loaded {len(docs)} pages from {pdf_file.name}")
            except Exception as e:
                print(f"[ERROR] Failed to load {pdf_file.name}: {e}")
        
        return documents
    
    def chunk_documents(
        self, 
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of documents to chunk
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of chunked documents
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"[INFO] Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    
    def create_vector_store(
        self, 
        documents: List[Document],
        force_recreate: bool = False
    ) -> FAISS:
        """
        Create or load FAISS vector store
        
        Args:
            documents: Documents to embed
            force_recreate: Force recreation even if store exists
            
        Returns:
            FAISS vector store
        """
        index_path = self.vector_db_path / "index.faiss"
        
        # Try to load existing vector store
        if index_path.exists() and not force_recreate:
            try:
                print("[INFO] Loading existing vector store...")
                self.vector_store = FAISS.load_local(
                    str(self.vector_db_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print("[INFO] Vector store loaded successfully")
                return self.vector_store
            except Exception as e:
                print(f"[WARNING] Failed to load vector store: {e}")
                print("[INFO] Creating new vector store...")
        
        # Create new vector store
        if not documents:
            raise ValueError("No documents provided for vector store creation")
        
        print("[INFO] Creating new vector store from documents...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        
        # Save vector store
        self.vector_store.save_local(str(self.vector_db_path))
        print(f"[INFO] Vector store saved to {self.vector_db_path}")
        
        return self.vector_store
    
    def build_knowledge_base(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        force_recreate: bool = False
    ):
        """
        Build complete knowledge base from PDFs
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            force_recreate: Force recreation of vector store
        """
        print("[INFO] Building knowledge base...")
        
        # Load PDFs
        documents = self.load_pdf_documents()
        if not documents:
            print("[WARNING] No documents loaded. Knowledge base will be empty.")
            return
        
        # Chunk documents
        chunks = self.chunk_documents(documents, chunk_size, chunk_overlap)
        
        # Create vector store
        self.create_vector_store(chunks, force_recreate)
        
        print("[INFO] Knowledge base built successfully!")
    
    def retrieve_relevant_context(
        self, 
        query: str, 
        k: int = 5
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: Query string
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        if self.vector_store is None:
            print("[WARNING] Vector store not initialized")
            return []
        
        try:
            docs = self.vector_store.similarity_search(query, k=k)
            return docs
        except Exception as e:
            print(f"[ERROR] Failed to retrieve documents: {e}")
            return []
    
    def generate_llm_response(
        self,
        prompt: str,
        model: str = "llama-3.3-70b-versatile",  # Updated to current model
        temperature: float = 0.3,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate response using Groq LLM
        
        Args:
            prompt: Input prompt
            model: Groq model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        if not self.groq_client:
            return "LLM not available. Please set GROQ_API_KEY."
        
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert in rotating machinery fault diagnosis. Provide detailed, technical explanations based on the context provided."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=model,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return chat_completion.choices[0].message.content
        
        except Exception as e:
            print(f"[ERROR] Groq API error: {e}")
            return f"Error generating LLM response: {str(e)}"
    
    def enhance_prediction(
        self,
        predicted_class: str,
        probabilities: Dict[str, float],
        model_name: str,
        class_index: int = 0,
        sensor_data_summary: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Enhance prediction with RAG-based explanation
        
        Args:
            predicted_class: Predicted fault class
            probabilities: Class probabilities
            model_name: Name of the prediction model
            class_index: Numeric class index
            sensor_data_summary: Optional summary of sensor data
            
        Returns:
            Enhanced prediction with explanation
        """
        # Build query for context retrieval
        query = f"rotating machinery {predicted_class} fault diagnosis symptoms causes maintenance"
        
        # Retrieve relevant context
        relevant_docs = self.retrieve_relevant_context(query, k=3)
        
        # Build context string
        context = "\n\n".join([doc.page_content for doc in relevant_docs[:3]])
        
        if not context:
            context = "No specific documentation available."
        
        # Build prompt for LLM
        confidence = probabilities.get(predicted_class, 0.0) * 100
        
        prompt = f"""Based on the following context from technical documentation, provide a detailed analysis of the predicted fault:

CONTEXT:
{context}

PREDICTION DETAILS:
- Model: {model_name}
- Predicted Fault: {predicted_class}
- Confidence: {confidence:.2f}%
- All Probabilities: {probabilities}
{f'- Sensor Data Summary: {sensor_data_summary}' if sensor_data_summary else ''}

Please provide:
1. A brief explanation of what this fault type means
2. Possible causes of this fault
3. Recommended actions or maintenance steps
4. Severity assessment based on the confidence level

Keep the response concise but informative (200-300 words).
"""
        
        # Generate LLM explanation
        llm_explanation = self.generate_llm_response(prompt)
        
        return {
            "predicted_class": predicted_class,
            "class_index": class_index,
            "probabilities": probabilities,
            "confidence": confidence,
            "model_name": model_name,
            "llm_explanation": llm_explanation,
            "retrieved_context": [
                {
                    "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown")
                }
                for doc in relevant_docs[:3]
            ]
        }
    
    def get_diagnostic_recommendations(
        self,
        predicted_class: str,
        confidence: float
    ) -> str:
        """
        Get specific diagnostic recommendations
        
        Args:
            predicted_class: Predicted fault class
            confidence: Prediction confidence (0-1)
            
        Returns:
            Diagnostic recommendations
        """
        query = f"{predicted_class} fault diagnostic procedures troubleshooting steps"
        relevant_docs = self.retrieve_relevant_context(query, k=2)
        
        context = "\n".join([doc.page_content for doc in relevant_docs[:2]])
        
        prompt = f"""Based on the following context, provide specific diagnostic recommendations for {predicted_class} with {confidence*100:.1f}% confidence:

CONTEXT:
{context}

Provide:
1. Immediate actions to take
2. Additional sensors or measurements needed
3. Safety considerations
4. When to schedule maintenance

Keep it practical and actionable (150-200 words).
"""
        
        return self.generate_llm_response(prompt, max_tokens=512)


# Singleton instance
_rag_pipeline_instance = None

def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline singleton"""
    global _rag_pipeline_instance
    if _rag_pipeline_instance is None:
        _rag_pipeline_instance = RAGPipeline()
    return _rag_pipeline_instance
