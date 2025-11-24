# app/main.py

from typing import Dict, List, Optional, Any
import os
from dotenv import load_dotenv

import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib

from app.rag_pipeline import get_rag_pipeline

# Load environment variables from .env file
load_dotenv()


# ===========================
#          CONFIG
# ===========================

MODEL_PATH_DUAL = Path("app/models/best_dual_branch_1DCNN_model_2.keras")
MODEL_PATH_INCEPTION = Path("app/models/best_inceptiontime_model.keras")
MODEL_PATH_MINIROCKET = Path("app/models/minirocket_w_ridge_pipeline.joblib")
MODEL_PATH_MINIROCKET_FFT = Path("app/models/minirocket_f_ridge_pipeline.joblib")

# Map from class index to label – adjust to match your training labels
IDX_TO_LABEL: Dict[int, str] = {
    0: "normal",
    1: "bearing_fault",
    2: "unbalance_fault",
    3: "misalignment_fault",
}


# ===========================
#      Pydantic Schemas
# ===========================


class DualBranchRequest(BaseModel):
    """
    Request body for prediction.

    Both arrays are 2D (no batch dimension):

      - time_waveform: (1024, 3)  -> [timesteps, channels]
      - fft_magnitude: (513, 3)   -> [timesteps, channels]

    For the MiniROCKET waveform model, only time_waveform is used.
    For the MiniROCKET FFT model, only fft_magnitude is used.
    For the fusion model, both are used.
    """

    time_waveform: List[List[float]]
    fft_magnitude: List[List[float]]


class PredictionResponse(BaseModel):
    model_name: str
    predicted_class: str
    class_index: int
    probabilities: Optional[Dict[str, float]] = None  # label -> prob


class RAGEnhancedPredictionResponse(BaseModel):
    """Enhanced prediction response with RAG-based explanation"""
    model_name: str
    predicted_class: str
    class_index: int
    probabilities: Dict[str, float]
    confidence: float
    llm_explanation: str
    retrieved_context: List[Dict[str, str]]
    diagnostic_recommendations: Optional[str] = None


# ===========================
#        FastAPI App
# ===========================

app = FastAPI(
    title="Rotating Machine Fault Classification API with RAG Enhancement",
    description=(
        "API that takes preprocessed time-domain and FFT features "
        "and predicts rotating machine faults using different models. "
        "Enhanced with RAG (Retrieval-Augmented Generation) for intelligent explanations."
    ),
    version="2.0.0",
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG pipeline on startup
rag_pipeline = None

# Load models once at startup
dual_branch_model = None
inception_model = None
minirocket_model = None
minirocket_fft_model = None

try:
    dual_branch_model = load_model(MODEL_PATH_DUAL)
    print(f"[INFO] Loaded dual-branch 1D CNN model from {MODEL_PATH_DUAL}")
except Exception as e:
    print(f"[ERROR] Could not load dual-branch model from {MODEL_PATH_DUAL}: {e}")

try:
    inception_model = load_model(MODEL_PATH_INCEPTION)
    print(f"[INFO] Loaded InceptionTime dual-branch model from {MODEL_PATH_INCEPTION}")
except Exception as e:
    print(
        f"[ERROR] Could not load InceptionTime model from {MODEL_PATH_INCEPTION}: {e}"
    )

try:
    minirocket_model = joblib.load(MODEL_PATH_MINIROCKET)
    print(
        f"[INFO] Loaded MiniROCKET+Ridge waveform pipeline from {MODEL_PATH_MINIROCKET}"
    )
except Exception as e:
    print(
        f"[ERROR] Could not load MiniROCKET waveform model from {MODEL_PATH_MINIROCKET}: {e}"
    )

try:
    minirocket_fft_model = joblib.load(MODEL_PATH_MINIROCKET_FFT)
    print(
        f"[INFO] Loaded MiniROCKET+Ridge FFT pipeline from {MODEL_PATH_MINIROCKET_FFT}"
    )
except Exception as e:
    print(
        f"[ERROR] Could not load MiniROCKET FFT model from {MODEL_PATH_MINIROCKET_FFT}: {e}"
    )


# ===========================
#        Helper Functions
# ===========================


def probs_to_dict(probs: np.ndarray) -> Dict[str, float]:
    """Convert a probability vector into {label: prob} dict."""
    probs = np.asarray(probs, dtype=float).flatten()
    return {IDX_TO_LABEL[i]: float(p) for i, p in enumerate(probs)}


def _predict_with_model(
    model, time_arr: np.ndarray, fft_arr: np.ndarray, model_fallback_name: str
):
    """
    Shared prediction logic for both dual-branch and InceptionTime models.
    Expects:
      - time_arr: (1024, 3)
      - fft_arr:  (513, 3)
    """
    # Validate shapes
    if time_arr.shape != (1024, 3):
        raise HTTPException(
            status_code=400,
            detail=f"time_waveform must have shape (1024, 3), got {time_arr.shape}",
        )

    if fft_arr.shape != (513, 3):
        raise HTTPException(
            status_code=400,
            detail=f"fft_magnitude must have shape (513, 3), got {fft_arr.shape}",
        )

    # Add batch dimension: (1, T, C)
    time_batch = time_arr[np.newaxis, ...]  # (1, 1024, 3)
    fft_batch = fft_arr[np.newaxis, ...]  # (1, 513, 3)

    # Predict
    try:
        preds = model.predict([time_batch, fft_batch])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    # preds: (1, num_classes)
    class_idx = int(np.argmax(preds, axis=1)[0])
    label = IDX_TO_LABEL.get(class_idx, f"class_{class_idx}")
    probs_dict = probs_to_dict(preds[0])

    return {
        "model_name": getattr(model, "name", model_fallback_name),
        "predicted_class": label,
        "class_index": class_idx,
        "probabilities": probs_dict,
    }


def _softmax_from_scores(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax from raw decision_function scores."""
    scores = np.asarray(scores, dtype=float).ravel()
    scores -= scores.max()
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()


def _predict_with_minirocket_waveform(model, time_arr: np.ndarray):
    """
    Prediction logic for MiniROCKET+Ridge pipeline on waveform data.

    - Uses only time_arr: (1024, 3)
    - Transposes to (1, 3, 1024) for MiniROCKET.
    """
    if time_arr.shape != (1024, 3):
        raise HTTPException(
            status_code=400,
            detail=f"time_waveform must have shape (1024, 3), got {time_arr.shape}",
        )

    # From (T, C) = (1024, 3) -> (C, T) = (3, 1024)
    X = np.transpose(time_arr, (1, 0))
    # Add batch dimension: (1, 3, 1024)
    X = X[np.newaxis, ...]

    try:
        scores = model.decision_function(X)  # (1, n_classes)
        preds = np.argmax(scores, axis=1)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"MiniROCKET waveform prediction failed: {e}"
        )

    class_idx = int(preds[0])
    label = IDX_TO_LABEL.get(class_idx, f"class_{class_idx}")

    probs = _softmax_from_scores(scores)
    probs_dict = {IDX_TO_LABEL[i]: float(p) for i, p in enumerate(probs)}

    return {
        "model_name": "MiniROCKET_Ridge_waveform",
        "predicted_class": label,
        "class_index": class_idx,
        "probabilities": probs_dict,
    }


def _predict_with_minirocket_fft(model, fft_arr: np.ndarray):
    """
    Prediction logic for MiniROCKET+Ridge pipeline on FFT data only.

    - Uses only fft_arr: (513, 3)
    - Transposes to (1, 3, 513) for MiniROCKET.
    """
    if fft_arr.shape != (513, 3):
        raise HTTPException(
            status_code=400,
            detail=f"fft_magnitude must have shape (513, 3), got {fft_arr.shape}",
        )

    # From (T, C) = (513, 3) -> (C, T) = (3, 513)
    X = np.transpose(fft_arr, (1, 0))
    # Add batch dimension: (1, 3, 513)
    X = X[np.newaxis, ...]

    try:
        scores = model.decision_function(X)  # (1, n_classes)
        preds = np.argmax(scores, axis=1)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"MiniROCKET FFT prediction failed: {e}"
        )

    class_idx = int(preds[0])
    label = IDX_TO_LABEL.get(class_idx, f"class_{class_idx}")

    probs = _softmax_from_scores(scores)
    probs_dict = {IDX_TO_LABEL[i]: float(p) for i, p in enumerate(probs)}

    return {
        "model_name": "MiniROCKET_Ridge_fft",
        "predicted_class": label,
        "class_index": class_idx,
        "probabilities": probs_dict,
    }


def _predict_with_minirocket_fusion(
    model_w, model_f, time_arr: np.ndarray, fft_arr: np.ndarray
):
    """
    Late fusion of waveform MiniROCKET and FFT MiniROCKET:

        logits_w = model_w.decision_function(X_w)
        logits_f = model_f.decision_function(X_f)
        logits_final = (logits_w + logits_f) / 2

    where:
      - time_arr: (1024, 3)  -> waveform
      - fft_arr:  (513, 3)   -> FFT
    """
    # Validate shapes
    if time_arr.shape != (1024, 3):
        raise HTTPException(
            status_code=400,
            detail=f"time_waveform must have shape (1024, 3), got {time_arr.shape}",
        )
    if fft_arr.shape != (513, 3):
        raise HTTPException(
            status_code=400,
            detail=f"fft_magnitude must have shape (513, 3), got {fft_arr.shape}",
        )

    # Waveform: (T, C) -> (C, T) -> (1, 3, 1024)
    X_w = np.transpose(time_arr, (1, 0))[np.newaxis, ...]
    # FFT: (T, C) -> (C, T) -> (1, 3, 513)
    X_f = np.transpose(fft_arr, (1, 0))[np.newaxis, ...]

    try:
        logits_w = model_w.decision_function(X_w)  # (1, n_classes)
        logits_f = model_f.decision_function(X_f)  # (1, n_classes)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"MiniROCKET fusion prediction failed: {e}"
        )

    # Late fusion: average logits
    logits_final = (logits_w + logits_f) / 2.0  # (1, n_classes)

    class_idx = int(np.argmax(logits_final, axis=1)[0])
    label = IDX_TO_LABEL.get(class_idx, f"class_{class_idx}")

    probs = _softmax_from_scores(logits_final)
    probs_dict = {IDX_TO_LABEL[i]: float(p) for i, p in enumerate(probs)}

    return {
        "model_name": "MiniROCKET_Ridge_fusion_waveform_fft",
        "predicted_class": label,
        "class_index": class_idx,
        "probabilities": probs_dict,
    }


# ===========================
#           Routes
# ===========================


@app.get("/")
def root():
    return {
        "message": "Rotating Machine Fault Classification API",
        "models": {
            "dual_branch_1d_cnn": {
                "loaded": dual_branch_model is not None,
                "path": Path(MODEL_PATH_DUAL),
            },
            "inceptiontime_dual_branch": {
                "loaded": inception_model is not None,
                "path": Path(MODEL_PATH_INCEPTION),
            },
            "minirocket_waveform": {
                "loaded": minirocket_model is not None,
                "path": Path(MODEL_PATH_MINIROCKET),
            },
            "minirocket_fft": {
                "loaded": minirocket_fft_model is not None,
                "path": Path(MODEL_PATH_MINIROCKET_FFT),
            },
            "minirocket_fusion": {
                "loaded": (minirocket_model is not None)
                and (minirocket_fft_model is not None),
                "requires": ["minirocket_waveform", "minirocket_fft"],
            },
        },
        "usage": {
            "dual_branch": "POST JSON to /predict/dual_branch",
            "inceptiontime": "POST JSON to /predict/inceptiontime",
            "minirocket_waveform": "POST JSON to /predict/minirocket_waveform",
            "minirocket_fft": "POST JSON to /predict/minirocket_fft",
            "minirocket_fusion": "POST JSON to /predict/minirocket_fusion",
        },
    }


@app.get("/health")
def health():
    """Simple health check endpoint for deployment platforms."""
    return {"status": "ok", "models_loaded": {
        "dual_branch": dual_branch_model is not None,
        "inceptiontime": inception_model is not None,
        "minirocket_waveform": minirocket_model is not None,
        "minirocket_fft": minirocket_fft_model is not None
    }}


@app.post("/predict/dual_branch", response_model=PredictionResponse)
def predict_dual_branch(body: DualBranchRequest):
    """
    Predict using the dual-branch 1D CNN model.
    """
    if dual_branch_model is None:
        raise HTTPException(
            status_code=500,
            detail="Dual-branch model not loaded on server. Check MODEL_PATH_DUAL and logs.",
        )

    time_arr = np.asarray(body.time_waveform, dtype=np.float32)
    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)

    result = _predict_with_model(
        dual_branch_model,
        time_arr,
        fft_arr,
        model_fallback_name="dual_branch_1d_cnn",
    )

    return PredictionResponse(**result)


@app.post("/predict/inceptiontime", response_model=PredictionResponse)
def predict_inceptiontime(body: DualBranchRequest):
    """
    Predict using the dual-branch InceptionTime model.
    """
    if inception_model is None:
        raise HTTPException(
            status_code=500,
            detail="InceptionTime model not loaded on server. Check MODEL_PATH_INCEPTION and logs.",
        )

    time_arr = np.asarray(body.time_waveform, dtype=np.float32)
    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)

    result = _predict_with_model(
        inception_model,
        time_arr,
        fft_arr,
        model_fallback_name="dual_branch_inceptiontime",
    )

    return PredictionResponse(**result)


@app.post("/predict/minirocket_waveform", response_model=PredictionResponse)
def predict_minirocket_waveform(body: DualBranchRequest):
    """
    Predict using the MiniROCKET + Ridge pipeline on waveform data only.

    - Uses only time_waveform (1024, 3).
    - fft_magnitude is ignored but kept in the schema for consistency.
    """
    if minirocket_model is None:
        raise HTTPException(
            status_code=500,
            detail="MiniROCKET waveform model not loaded on server. Check MODEL_PATH_MINIROCKET and logs.",
        )

    time_arr = np.asarray(body.time_waveform, dtype=np.float32)

    result = _predict_with_minirocket_waveform(minirocket_model, time_arr)

    return PredictionResponse(**result)


@app.post("/predict/minirocket_fft", response_model=PredictionResponse)
def predict_minirocket_fft(body: DualBranchRequest):
    """
    Predict using the MiniROCKET + Ridge pipeline on FFT data only.

    - Uses only fft_magnitude (513, 3).
    - time_waveform is ignored but kept in the schema for consistency.
    """
    if minirocket_fft_model is None:
        raise HTTPException(
            status_code=500,
            detail="MiniROCKET FFT model not loaded on server. Check MODEL_PATH_MINIROCKET_FFT and logs.",
        )

    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)

    result = _predict_with_minirocket_fft(minirocket_fft_model, fft_arr)

    return PredictionResponse(**result)


@app.post("/predict/minirocket_fusion", response_model=PredictionResponse)
def predict_minirocket_fusion(body: DualBranchRequest):
    """
    Predict using the late-fusion MiniROCKET model:

      - Waveform MiniROCKET + FFT MiniROCKET
      - Uses both time_waveform and fft_magnitude.
    """
    if (minirocket_model is None) or (minirocket_fft_model is None):
        raise HTTPException(
            status_code=500,
            detail=(
                "MiniROCKET fusion requires both waveform and FFT models to be loaded. "
                "Check MODEL_PATH_MINIROCKET and MODEL_PATH_MINIROCKET_FFT and logs."
            ),
        )

    time_arr = np.asarray(body.time_waveform, dtype=np.float32)
    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)

    result = _predict_with_minirocket_fusion(
        minirocket_model,
        minirocket_fft_model,
        time_arr,
        fft_arr,
    )

    return PredictionResponse(**result)


# ===========================
#    RAG-Enhanced Endpoints
# ===========================

@app.on_event("startup")
async def startup_event():
    """Initialize RAG pipeline on startup"""
    global rag_pipeline
    try:
        rag_pipeline = get_rag_pipeline()
        # Try to load existing vector store, don't build if not present
        try:
            rag_pipeline.create_vector_store([], force_recreate=False)
        except:
            print("[INFO] No existing vector store found. Use /rag/build-kb to create one.")
    except Exception as e:
        print(f"[WARNING] RAG pipeline initialization failed: {e}")


@app.post("/rag/build-knowledge-base")
async def build_knowledge_base(
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    force_recreate: bool = False
):
    """
    Build or rebuild the knowledge base from PDF documents.
    PDFs should be placed in data/knowledge_base/ directory.
    """
    try:
        if rag_pipeline is None:
            raise HTTPException(
                status_code=500,
                detail="RAG pipeline not initialized"
            )
        
        rag_pipeline.build_knowledge_base(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_recreate=force_recreate
        )
        
        return {
            "status": "success",
            "message": "Knowledge base built successfully",
            "parameters": {
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "force_recreate": force_recreate
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to build knowledge base: {str(e)}"
        )


@app.post("/rag/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF document to the knowledge base"""
    try:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are accepted"
            )
        
        # Save uploaded file
        pdf_dir = Path("data/knowledge_base")
        pdf_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = pdf_dir / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return {
            "status": "success",
            "message": f"PDF '{file.filename}' uploaded successfully",
            "filename": file.filename,
            "path": str(file_path),
            "note": "Run /rag/build-knowledge-base to index this document"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to upload PDF: {str(e)}"
        )


@app.post("/predict/rag/dual_branch", response_model=RAGEnhancedPredictionResponse)
def predict_dual_branch_rag(body: DualBranchRequest):
    """
    Predict using dual-branch model with RAG-enhanced explanation
    """
    try:
        print("\n" + "="*80)
        print("[DEBUG] RAG Endpoint called")
        print("="*80)
        
        if dual_branch_model is None:
            raise HTTPException(
                status_code=500,
                detail="Dual-branch model not loaded"
            )
        
        if rag_pipeline is None or rag_pipeline.vector_store is None:
            raise HTTPException(
                status_code=500,
                detail="RAG pipeline not initialized. Build knowledge base first."
            )
        
        print("[DEBUG] Models and RAG pipeline verified OK")
        
        # Get base prediction
        time_arr = np.asarray(body.time_waveform, dtype=np.float32)
        fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)
        
        print(f"[DEBUG] Input shapes - Time: {time_arr.shape}, FFT: {fft_arr.shape}")
        
        result = _predict_with_model(
            dual_branch_model,
            time_arr,
            fft_arr,
            model_fallback_name="dual_branch_1d_cnn",
        )
        
        print(f"[DEBUG] Base prediction complete: {result['predicted_class']}")
        
        # Enhance with RAG
        print("[DEBUG] Calling enhance_prediction...")
        enhanced_result = rag_pipeline.enhance_prediction(
            predicted_class=result["predicted_class"],
            class_index=result["class_index"],
            probabilities=result["probabilities"],
            model_name=result["model_name"]
        )
        
        print("[DEBUG] Enhanced prediction complete")
        
        # Add diagnostic recommendations
        print("[DEBUG] Getting diagnostic recommendations...")
        enhanced_result["diagnostic_recommendations"] = rag_pipeline.get_diagnostic_recommendations(
            predicted_class=result["predicted_class"],
            confidence=enhanced_result["confidence"] / 100
        )
        
        print("[DEBUG] RAG endpoint complete successfully")
        print("="*80 + "\n")
        
        return RAGEnhancedPredictionResponse(**enhanced_result)
        
    except Exception as e:
        print(f"\n[ERROR] RAG endpoint failed with exception:")
        print(f"[ERROR] Type: {type(e).__name__}")
        print(f"[ERROR] Message: {str(e)}")
        import traceback
        print(f"[ERROR] Traceback:\n{traceback.format_exc()}")
        print("="*80 + "\n")
        raise HTTPException(
            status_code=500,
            detail=f"RAG prediction failed: {type(e).__name__}: {str(e)}"
        )


@app.post("/predict/rag/inceptiontime", response_model=RAGEnhancedPredictionResponse)
def predict_inceptiontime_rag(body: DualBranchRequest):
    """
    Predict using InceptionTime model with RAG-enhanced explanation
    """
    if inception_model is None:
        raise HTTPException(
            status_code=500,
            detail="InceptionTime model not loaded"
        )
    
    if rag_pipeline is None or rag_pipeline.vector_store is None:
        raise HTTPException(
            status_code=500,
            detail="RAG pipeline not initialized. Build knowledge base first."
        )
    
    time_arr = np.asarray(body.time_waveform, dtype=np.float32)
    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)
    
    result = _predict_with_model(
        inception_model,
        time_arr,
        fft_arr,
        model_fallback_name="dual_branch_inceptiontime",
    )
    
    enhanced_result = rag_pipeline.enhance_prediction(
        predicted_class=result["predicted_class"],
        class_index=result["class_index"],
        probabilities=result["probabilities"],
        model_name=result["model_name"]
    )
    
    enhanced_result["diagnostic_recommendations"] = rag_pipeline.get_diagnostic_recommendations(
        predicted_class=result["predicted_class"],
        confidence=enhanced_result["confidence"] / 100
    )
    
    return RAGEnhancedPredictionResponse(**enhanced_result)


@app.post("/predict/rag/minirocket_fusion", response_model=RAGEnhancedPredictionResponse)
def predict_minirocket_fusion_rag(body: DualBranchRequest):
    """
    Predict using MiniROCKET fusion with RAG-enhanced explanation
    """
    if (minirocket_model is None) or (minirocket_fft_model is None):
        raise HTTPException(
            status_code=500,
            detail="MiniROCKET fusion models not loaded"
        )
    
    if rag_pipeline is None or rag_pipeline.vector_store is None:
        raise HTTPException(
            status_code=500,
            detail="RAG pipeline not initialized. Build knowledge base first."
        )
    
    time_arr = np.asarray(body.time_waveform, dtype=np.float32)
    fft_arr = np.asarray(body.fft_magnitude, dtype=np.float32)
    
    result = _predict_with_minirocket_fusion(
        minirocket_model,
        minirocket_fft_model,
        time_arr,
        fft_arr,
    )
    
    enhanced_result = rag_pipeline.enhance_prediction(
        predicted_class=result["predicted_class"],
        class_index=result["class_index"],
        probabilities=result["probabilities"],
        model_name=result["model_name"]
    )
    
    enhanced_result["diagnostic_recommendations"] = rag_pipeline.get_diagnostic_recommendations(
        predicted_class=result["predicted_class"],
        confidence=enhanced_result["confidence"] / 100
    )
    
    return RAGEnhancedPredictionResponse(**enhanced_result)


@app.get("/rag/status")
def rag_status():
    """Get RAG pipeline status"""
    if rag_pipeline is None:
        return {
            "initialized": False,
            "vector_store_ready": False,
            "groq_api_configured": False
        }
    
    return {
        "initialized": True,
        "vector_store_ready": rag_pipeline.vector_store is not None,
        "groq_api_configured": rag_pipeline.groq_client is not None,
        "embedding_model": rag_pipeline.embedding_model_name,
        "pdf_directory": str(rag_pipeline.pdf_dir),
        "vector_db_path": str(rag_pipeline.vector_db_path)
    }

