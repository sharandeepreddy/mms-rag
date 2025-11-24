---
title: Rotor AI Fault Detection
emoji: 🔧
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 5.7.1
app_file: app.py
pinned: false
license: mit
---

# Rotor AI - Machine Fault Detection

AI-powered fault diagnosis system for rotating machinery with RAG-enhanced predictions.

## Features

- 🤖 **5 ML Models**: Dual-Branch CNN, InceptionTime, MiniROCKET variants
- ✨ **RAG Enhancement**: LLM-powered explanations using Groq API
- 📊 **Real-time Predictions**: Upload CSV sensor data for instant analysis
- 🔍 **Knowledge Base**: PDF document integration via FAISS vector store
- 💡 **Diagnostic Recommendations**: AI-generated maintenance guidance

## Detectable Faults

1. **Normal** - Healthy machine operation
2. **Bearing Fault** - Bearing defects or wear
3. **Unbalance Fault** - Rotor mass imbalance
4. **Misalignment Fault** - Shaft misalignment

## How to Use

1. Upload a CSV file with sensor data (1024 samples, 3 axes: X, Y, Z)
2. Select your preferred ML model
3. Enable RAG for AI-powered explanations (requires Groq API key)
4. Click "Predict Fault" to get results

## Configuration

Set your Groq API key in Hugging Face Space Settings:
- Go to Settings → Variables
- Add: `GROQ_API_KEY` = your_api_key_here

## CSV Format

**Format 1** (Axis rows):
```
timestamp,axis,1,2,3,...,1024
2025-11-22 10:00:00,X,0.1,0.2,0.3,...
2025-11-22 10:00:00,Y,0.1,0.2,0.3,...
2025-11-22 10:00:00,Z,0.1,0.2,0.3,...
```

**Format 2** (Column format):
```
X,Y,Z
0.1,0.1,0.1
0.2,0.2,0.2
...
(1024 rows)
```

## Tech Stack

- **ML**: TensorFlow, scikit-learn, MiniROCKET
- **RAG**: LangChain, FAISS, Groq LLM
- **UI**: Gradio
- **Processing**: NumPy, Pandas, SciPy
