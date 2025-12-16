import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
import numpy as np
from recommendation import cnv, dme, drusen, normal
import tempfile

# Page configuration
st.set_page_config(
    page_title="OCT Retinal Analysis",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
    <style>
    /* Main theme colors */
    :root {
        --primary-color: #4F46E5;
        --secondary-color: #06B6D4;
        --background-dark: #0F172A;
        --card-background: #1E293B;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #E2E8F0;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    h1 {
        background: linear-gradient(135deg, #667EEA 0%, #06B6D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* Card styling */
    .stMarkdown {
        color: #CBD5E1;
    }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667EEA 0%, #06B6D4 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 12px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #1E293B;
        border: 2px dashed #4F46E5;
        border-radius: 16px;
        padding: 2rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #06B6D4;
        background: #2D3748;
    }
    
    /* Success/Info boxes */
    .stSuccess, .stInfo {
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: #1E293B;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #667EEA !important;
    }
    
    /* Feature cards */
    .feature-card {
        background: linear-gradient(135deg, #1E293B 0%, #2D3748 100%);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid #334155;
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        border-color: #4F46E5;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .stat-card {
        background: linear-gradient(135deg, #667EEA 0%, #06B6D4 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        color: white;
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)

# Tensorflow Model Prediction
def model_prediction(test_image_path):
    model = tf.keras.models.load_model("Trained_Model.h5")
    img = tf.keras.utils.load_img(test_image_path, target_size=(224, 224))
    x = tf.keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    predictions = model.predict(x)
    return np.argmax(predictions)

# Sidebar
with st.sidebar:
    st.markdown("# 👁️ **Navigation**")
    st.markdown("---")
    app_mode = st.selectbox(
        "Choose a page",
        ["🏠 Home", "ℹ️ About", "🔬 Disease Identification"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### Quick Stats")
    st.markdown("""
    <div style='background: rgba(79, 70, 229, 0.1); padding: 1rem; border-radius: 8px; margin: 1rem 0;'>
        <div style='font-size: 1.8rem; font-weight: 700; color: #667EEA;'>84,495</div>
        <div style='font-size: 0.85rem; color: #94A3B8;'>OCT Images Analyzed</div>
    </div>
    <div style='background: rgba(6, 182, 212, 0.1); padding: 1rem; border-radius: 8px; margin: 1rem 0;'>
        <div style='font-size: 1.8rem; font-weight: 700; color: #06B6D4;'>4</div>
        <div style='font-size: 0.85rem; color: #94A3B8;'>Disease Categories</div>
    </div>
    <div style='background: rgba(16, 185, 129, 0.1); padding: 1rem; border-radius: 8px; margin: 1rem 0;'>
        <div style='font-size: 1.8rem; font-weight: 700; color: #10B981;'>99.6%</div>
        <div style='font-size: 0.85rem; color: #94A3B8;'>Accuracy Rate</div>
    </div>
    """, unsafe_allow_html=True)

# Main Page
if app_mode == "🏠 Home":
    st.markdown("# OCT Retinal Analysis Platform")
    st.markdown("### AI-Powered Diagnostic Tool for Retinal Disease Detection")
    st.markdown("---")
    
    # Hero section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **Optical Coherence Tomography (OCT)** is a revolutionary imaging technique providing 
        high-resolution cross-sectional images of the retina. Our platform leverages advanced 
        machine learning to automate the analysis of OCT scans, enabling faster and more 
        accurate diagnosis of retinal diseases.
        
        With over **30 million OCT scans** performed annually worldwide, our AI-powered 
        solution helps reduce the diagnostic burden on healthcare professionals while 
        improving patient outcomes.
        """)
    
    with col2:
        st.markdown("""
        <div class='stat-card'>
            <div class='stat-number'>⚡</div>
            <div class='stat-label'>Instant Analysis</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## 🎯 Key Features")
    
    # Feature cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='feature-card'>
            <div class='feature-icon'>🤖</div>
            <h3>AI-Powered Analysis</h3>
            <p>State-of-the-art deep learning models trained on 84,000+ verified OCT images for accurate classification.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='feature-card'>
            <div class='feature-icon'>⚡</div>
            <h3>Instant Results</h3>
            <p>Get diagnostic predictions in seconds, streamlining your clinical workflow significantly.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='feature-card'>
            <div class='feature-icon'>🎯</div>
            <h3>High Accuracy</h3>
            <p>Multi-tier verification system ensures reliable detection across all disease categories.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## 🔬 Detectable Conditions")
    
    # Disease categories
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔴 Choroidal Neovascularization (CNV)
        Characterized by neovascular membrane formation with subretinal fluid accumulation.
        
        ### 🔵 Diabetic Macular Edema (DME)
        Retinal thickening accompanied by intraretinal fluid, common in diabetic patients.
        """)
    
    with col2:
        st.markdown("""
        ### 🟡 Drusen (Early AMD)
        Presence of multiple drusen deposits indicating early age-related macular degeneration.
        
        ### 🟢 Normal Retina
        Healthy retinal structure with preserved foveal contour and absence of pathology.
        """)
    
    st.markdown("---")
    st.markdown("## 🚀 Getting Started")
    
    st.info("""
    **Ready to analyze OCT scans?** Navigate to the **Disease Identification** page 
    using the sidebar menu to upload and analyze your images instantly.
    """)

# About Project
elif app_mode == "ℹ️ About":
    st.markdown("# About This Project")
    st.markdown("### Understanding Our Dataset & Methodology")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📊 Dataset", "🔬 Methodology", "🏥 Sources"])
    
    with tab1:
        st.markdown("## Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>84,495</div>
                <div class='stat-label'>Total Images</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>4</div>
                <div class='stat-label'>Categories</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>3</div>
                <div class='stat-label'>Data Splits</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>JPEG</div>
                <div class='stat-label'>Image Format</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        ### 📁 Dataset Structure
        
        The dataset is meticulously organized into three folders:
        - **Train**: For model training
        - **Test**: For model evaluation
        - **Validation**: For hyperparameter tuning
        
        Each folder contains subfolders for the four image categories:
        - **NORMAL**: Healthy retinal scans
        - **CNV**: Choroidal Neovascularization cases
        - **DME**: Diabetic Macular Edema cases
        - **DRUSEN**: Early AMD with drusen deposits
        
        ### 🏷️ Labeling Convention
        
        Images follow a systematic naming pattern: `(disease)-(patient_ID)-(image_number)`
        
        This ensures traceability and prevents data leakage during model training.
        """)
    
    with tab2:
        st.markdown("## Quality Control Process")
        
        st.markdown("""
        ### 🎯 Multi-Tier Verification System
        
        Our dataset underwent rigorous quality control through a three-tier grading system:
        
        #### **Tier 1: Initial Quality Control**
        - Conducted by trained undergraduate and medical students
        - Passed OCT interpretation course requirements
        - Excluded images with severe artifacts or resolution issues
        
        #### **Tier 2: Expert Ophthalmologist Review**
        - Four independent ophthalmologists graded each image
        - Recorded presence/absence of:
          - Choroidal neovascularization
          - Macular edema
          - Drusen deposits
          - Other visible pathologies
        
        #### **Tier 3: Senior Specialist Verification**
        - Two senior retinal specialists (20+ years experience each)
        - Final verification of true labels
        - Arbitration of any disagreements
        
        ### ✅ Validation Subset
        
        A separate validation subset of **993 scans** was independently graded by two 
        ophthalmologists, with a senior retinal specialist arbitrating any disagreements 
        to account for human error.
        """)
    
    with tab3:
        st.markdown("## Data Sources")
        
        st.markdown("""
        ### 🏥 Contributing Medical Centers
        
        OCT images were collected from renowned institutions worldwide between 
        **July 1, 2013** and **March 1, 2017**:
        
        - **Shiley Eye Institute** - University of California San Diego, USA
        - **California Retinal Research Foundation** - USA
        - **Medical Center Ophthalmology Associates** - USA
        - **Shanghai First People's Hospital** - China
        - **Beijing Tongren Eye Center** - China
        
        ### 🔬 Imaging Equipment
        
        All images were acquired using **Spectralis OCT** (Heidelberg Engineering, Germany), 
        ensuring consistency in image quality and characteristics across the dataset.
        
        ### 👥 Patient Demographics
        
        The dataset spans a diverse patient population from multiple geographic regions, 
        providing comprehensive coverage of various retinal conditions and presentations.
        """)

# Prediction Page
elif app_mode == "🔬 Disease Identification":
    st.markdown("# Disease Identification")
    st.markdown("### Upload an OCT scan for instant AI-powered analysis")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload OCT Image")
        test_image = st.file_uploader(
            "Choose an OCT scan image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload a high-quality OCT scan for analysis"
        )
        
        if test_image is not None:
            st.success("✅ Image uploaded successfully!")
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=test_image.name) as tmp_file:
                tmp_file.write(test_image.read())
                temp_file_path = tmp_file.name
            
            # Display uploaded image
            st.image(test_image, caption="Uploaded OCT Scan", use_column_width=True)
            
            # Predict button
            if st.button("🔍 Analyze Image"):
                with st.spinner("🤖 AI is analyzing your scan..."):
                    result_index = model_prediction(temp_file_path)
                    class_name = ['CNV', 'DME', 'DRUSEN', 'NORMAL']
                    predicted_class = class_name[result_index]
    
    with col2:
        if test_image is not None and 'predicted_class' in locals():
            # Display results
            st.markdown("### 📊 Analysis Results")
            
            # Result badge
            if predicted_class == 'NORMAL':
                badge_color = "#10B981"
                icon = "✅"
            elif predicted_class == 'CNV':
                badge_color = "#EF4444"
                icon = "🔴"
            elif predicted_class == 'DME':
                badge_color = "#3B82F6"
                icon = "🔵"
            else:  # DRUSEN
                badge_color = "#F59E0B"
                icon = "🟡"
            
            st.markdown(f"""
            <div style='background: {badge_color}; padding: 2rem; border-radius: 16px; text-align: center; margin: 1rem 0;'>
                <div style='font-size: 3rem; margin-bottom: 0.5rem;'>{icon}</div>
                <div style='font-size: 2rem; font-weight: 700; color: white;'>{predicted_class}</div>
                <div style='font-size: 1rem; color: rgba(255,255,255,0.9); margin-top: 0.5rem;'>Detected Condition</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Detailed information
            with st.expander("📚 Learn More About This Condition", expanded=True):
                if result_index == 0:  # CNV
                    st.markdown("### Choroidal Neovascularization (CNV)")
                    st.write("OCT scan showing **CNV with subretinal fluid**.")
                    st.markdown(cnv)
                
                elif result_index == 1:  # DME
                    st.markdown("### Diabetic Macular Edema (DME)")
                    st.write("OCT scan showing **DME with retinal thickening and intraretinal fluid**.")
                    st.markdown(dme)
                
                elif result_index == 2:  # DRUSEN
                    st.markdown("### Drusen (Early AMD)")
                    st.write("OCT scan showing **drusen deposits in early AMD**.")
                    st.markdown(drusen)
                
                elif result_index == 3:  # NORMAL
                    st.markdown("### Normal Retina")
                    st.write("OCT scan showing a **normal retina with preserved foveal contour**.")
                    st.markdown(normal)
            
            st.info("💡 **Note**: This is an AI-assisted diagnostic tool. Always consult with a qualified ophthalmologist for final diagnosis and treatment decisions.")
        
        else:
            st.markdown("### 📋 Instructions")
            st.markdown("""
            1. **Upload** an OCT scan image using the file uploader
            2. **Click** the "Analyze Image" button
            3. **Review** the AI-generated diagnosis and recommendations
            4. **Consult** with your ophthalmologist for treatment planning
            
            ---
            
            #### ✨ Supported Conditions:
            - 🔴 Choroidal Neovascularization (CNV)
            - 🔵 Diabetic Macular Edema (DME)
            - 🟡 Drusen (Early AMD)
            - 🟢 Normal Retina
            """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748B; padding: 2rem 0;'>
    <p>© 2024 OCT Retinal Analysis Platform | AI-Powered Diagnostic Tool</p>
    <p style='font-size: 0.85rem;'>⚠️ For research and educational purposes. Always consult healthcare professionals.</p>
</div>
""", unsafe_allow_html=True)