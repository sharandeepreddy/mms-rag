import streamlit as st
import pandas as pd
import numpy as np
import requests
from io import StringIO
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Rotor AI - Fault Detection",
    page_icon="🔧",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 0.75rem;
        border: none;
        border-radius: 8px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        margin: 20px 0;
    }
    .confidence-box {
        padding: 15px;
        border-radius: 8px;
        background: #28a745;
        color: white;
        font-size: 20px;
        text-align: center;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("🔧 Rotor AI Fault Detection")
st.markdown("### Advanced Machine Learning for Rotating Machinery Diagnostics")
st.markdown("---")

# API endpoint
API_BASE_URL = "http://localhost:8000"

# Models that have RAG-enhanced endpoints implemented in the backend
RAG_SUPPORTED = {"dual_branch", "inceptiontime", "minirocket_fusion"}

def parse_csv(uploaded_file):
    """Parse CSV file and extract vibration data.

    Heuristics:
    - If there are 4 columns and the first looks like a monotonically increasing index or timestamp, drop it.
    - Use the next 3 numeric columns as X/Y/Z.
    - Require >= 1024 rows.
    """
    try:
        content = uploaded_file.getvalue().decode("utf-8")
        df = pd.read_csv(StringIO(content))

        # Drop non-numeric columns
        numeric_df = df.select_dtypes(include=["number"]).copy()
        if numeric_df.shape[1] < 3:
            st.error("CSV must contain at least 3 numeric columns for X, Y, Z.")
            return None, None

        # If we have 4+ numeric columns and first looks like a timestamp/index (strictly increasing)
        if numeric_df.shape[1] >= 4:
            first_col = numeric_df.iloc[:, 0].values
            if np.all(np.diff(first_col) > 0):
                # Drop first column as timestamp/index
                numeric_df = numeric_df.iloc[:, 1:]

        # Take first 3 numeric columns
        vibration_data = numeric_df.iloc[:, :3].values

        if vibration_data.shape[0] < 1024:
            st.error(f"CSV must have at least 1024 rows, found {vibration_data.shape[0]}")
            return None, None

        time_waveform = vibration_data[:1024].tolist()

        # FFT magnitude (rfft -> length 513 for 1024 samples)
        fft_magnitude = []
        for axis in range(3):
            axis_data = vibration_data[:1024, axis]
            fft_result = np.fft.rfft(axis_data)
            magnitude = np.abs(fft_result)[:513]
            if axis == 0:
                fft_magnitude = [[float(m), 0.0, 0.0] for m in magnitude]
            else:
                for i, m in enumerate(magnitude):
                    fft_magnitude[i][axis] = float(m)

        return time_waveform, fft_magnitude
    except Exception as e:
        st.error(f"Error parsing CSV: {e}")
        return None, None

def make_prediction(model, time_waveform, fft_magnitude, use_rag=False):
    """Make prediction using the FastAPI backend"""
    try:
        # Prepare request
        endpoint = f"{API_BASE_URL}/predict/rag/{model}" if use_rag else f"{API_BASE_URL}/predict/{model}"
        
        payload = {
            "time_waveform": time_waveform,
            "fft_magnitude": fft_magnitude
        }
        
        # Make request
        response = requests.post(endpoint, json=payload, timeout=30)
        
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"API Error: {response.status_code} - {response.text}"
            
    except Exception as e:
        return None, f"Error: {str(e)}"

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model_options = {
        "Dual-Branch 1D CNN": "dual_branch",
        "InceptionTime": "inceptiontime",
        "MiniROCKET Fusion": "minirocket_fusion",
        "MiniROCKET (Time Domain)": "minirocket_waveform",
        "MiniROCKET (Frequency Domain)": "minirocket_fft"
    }
    
    selected_model_name = st.selectbox(
        "Select Model",
        options=list(model_options.keys())
    )
    selected_model = model_options[selected_model_name]
    
    # RAG toggle (initial request)
    requested_rag = st.checkbox(
        "Enable RAG (AI Explanations)",
        value=False,
        help="Get detailed AI-powered explanations and diagnostic recommendations"
    )

    # Enforce supported RAG models
    if requested_rag and selected_model not in RAG_SUPPORTED:
        st.warning("RAG explanations are only available for Dual-Branch, InceptionTime, and MiniROCKET Fusion models.")
        use_rag = False
    else:
        use_rag = requested_rag
    
    st.markdown("---")
    st.info("📁 Upload a CSV file with vibration data (X, Y, Z columns)")
    
    # API status (fallback to /docs since /health not implemented)
    try:
        health = requests.get(f"{API_BASE_URL}/docs", timeout=5)
        if health.status_code == 200:
            st.success("✅ API Connected")
        else:
            st.error(f"❌ API Error ({health.status_code})")
    except Exception as e:
        st.error(f"❌ API Not Available ({e})")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Data")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload vibration data in CSV format"
    )
    
    if uploaded_file is not None:
        st.success(f"File uploaded: {uploaded_file.name}")
        
        # Parse the CSV
        with st.spinner("Processing CSV..."):
            time_waveform, fft_magnitude = parse_csv(uploaded_file)
        
        if time_waveform is not None:
            st.success(f"✅ Processed {len(time_waveform)} samples")
            
            # Show preview
            with st.expander("📊 Preview Data"):
                preview_df = pd.DataFrame(
                    time_waveform[:10],
                    columns=['X', 'Y', 'Z']
                )
                st.dataframe(preview_df)
            
            # Predict button
            if st.button("🚀 Predict Fault", type="primary"):
                with st.spinner("Analyzing vibration data..."):
                    result, error = make_prediction(
                        selected_model,
                        time_waveform,
                        fft_magnitude,
                        use_rag
                    )
                
                if error:
                    st.error(error)
                elif result:
                    # Store result in session state
                    st.session_state['result'] = result
                    st.session_state['use_rag'] = use_rag
                    st.rerun()

with col2:
    st.header("📊 Results")
    
    if 'result' in st.session_state:
        result = st.session_state['result']
        use_rag_result = st.session_state.get('use_rag', False)
        
        # Predicted fault
        predicted_class = result.get('predicted_class', 'Unknown')
        fault_name = predicted_class.replace('_', ' ').title()
        
        st.markdown(f'<div class="prediction-box">🎯 {fault_name}</div>', unsafe_allow_html=True)
        
        # Confidence
        confidence = result.get('confidence', 0)
        st.markdown(f'<div class="confidence-box">📈 Confidence: {confidence:.2f}%</div>', unsafe_allow_html=True)
        
        # Probabilities chart
        if 'probabilities' in result:
            st.subheader("Fault Probabilities")
            probs = result['probabilities']
            
            fig = go.Figure(data=[
                go.Bar(
                    x=list(probs.values()),
                    y=[name.replace('_', ' ').title() for name in probs.keys()],
                    orientation='h',
                    marker=dict(
                        color=['#667eea' if name == predicted_class else '#cccccc' 
                               for name in probs.keys()]
                    )
                )
            ])
            
            fig.update_layout(
                xaxis_title="Probability (%)",
                yaxis_title="Fault Type",
                height=300,
                margin=dict(l=0, r=0, t=30, b=0)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # RAG results
        if use_rag_result:
            if 'llm_explanation' in result:
                st.subheader("🤖 AI Analysis")
                st.markdown(f"**{result['llm_explanation']}**")
            
            if 'diagnostic_recommendations' in result:
                st.subheader("🔍 Diagnostic Recommendations")
                st.info(result['diagnostic_recommendations'])
            
            if 'retrieved_context' in result:
                with st.expander("📚 Retrieved Knowledge Base Context"):
                    for i, context in enumerate(result['retrieved_context'], 1):
                        st.text_area(f"Context {i}", context, height=100)
    else:
        st.info("👈 Upload a CSV file and click 'Predict Fault' to see results")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>Powered by Deep Learning & RAG Technology</p>
    </div>
    """,
    unsafe_allow_html=True
)
