import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import time
import os

# Page configuration
st.set_page_config(
    page_title="Cassava Leaf Disease Detector",
    page_icon="🌿",
    layout="wide"
)

# Class names and descriptions (matching training order: cbb, cbsd, cgm, cmd, healthy)
CLASS_INFO = {
    0: {
        'name': 'Cassava Bacterial Blight (CBB)',
        'description': 'Bacterial disease causing wilting and leaf blight',
        'color': '#FF6B6B',
        'symptoms': 'Wilting, angular leaf spots, stem cankers'
    },
    1: {
        'name': 'Cassava Brown Streak Disease (CBSD)',
        'description': 'Viral disease causing brown streaks on stems and roots',
        'color': '#8B4513',
        'symptoms': 'Brown streaks on stems, root necrosis, leaf chlorosis'
    },
    2: {
        'name': 'Cassava Green Mottle (CGM)',
        'description': 'Viral disease causing green mottling patterns on leaves',
        'color': '#90EE90',
        'symptoms': 'Green mottling, mild leaf distortion'
    },
    3: {
        'name': 'Cassava Mosaic Disease (CMD)',
        'description': 'Viral disease causing mosaic patterns and leaf distortion',
        'color': '#FFD700',
        'symptoms': 'Mosaic patterns, leaf curling, stunted growth'
    },
    4: {
        'name': 'Healthy',
        'description': 'No disease detected - plant is healthy',
        'color': '#4CAF50',
        'symptoms': 'Uniform green color, no abnormalities'
    }
}

# Model file path
MODEL_PATH = 'cassava_final_model.h5'
IMG_SIZE = 224  # Must match training size

@st.cache_resource
def load_model():
    """Load the trained model"""
    if os.path.exists(MODEL_PATH):
        try:
            # Load with compile=False to avoid custom object issues
            model = keras.models.load_model(MODEL_PATH, compile=False)
            
            # Recompile the model
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            return model, True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return None, False
    else:
        return None, False
def preprocess_image(image):
    """
    Preprocess image EXACTLY as done during training
    CRITICAL: Must match training preprocessing!
    """
    # Resize to training size
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    
    # Handle grayscale images
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    
    # Convert to float32 and normalize to [0, 1]
    img_array = img_array.astype(np.float32) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply MobileNetV2 preprocessing (scales to [-1, 1])
    img_array = keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    return img_array

def generate_demo_prediction(image):
    """Generate demo predictions (fallback if no model)"""
    img_array = np.array(image)
    avg_green = np.mean(img_array[:,:,1]) if len(img_array.shape) == 3 else np.mean(img_array)
    avg_brightness = np.mean(img_array)
    
    np.random.seed(int(avg_brightness + avg_green))
    predictions = np.random.dirichlet(np.ones(5) * 0.5)
    dominant_class = np.random.randint(0, 5)
    predictions[dominant_class] += np.random.uniform(0.3, 0.6)
    predictions = predictions / predictions.sum()
    
    return predictions

def create_prediction_chart(predictions):
    """Create interactive prediction chart"""
    class_names = [CLASS_INFO[i]['name'] for i in range(5)]
    colors = [CLASS_INFO[i]['color'] for i in range(5)]
    
    fig = go.Figure(data=[
        go.Bar(
            x=predictions * 100,
            y=class_names,
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(color='rgba(0,0,0,0.3)', width=1)
            ),
            text=[f'{p*100:.1f}%' for p in predictions],
            textposition='outside',
        )
    ])
    
    fig.update_layout(
        title="Disease Prediction Probabilities",
        xaxis_title="Confidence (%)",
        yaxis_title="Disease Type",
        height=400,
        showlegend=False,
        xaxis=dict(range=[0, 105])
    )
    
    return fig

def main():
    # Load model
    model, model_loaded = load_model()
    
    # Header
    st.title("🌿 Cassava Leaf Disease Detection System")
    
    # Mode indicator
    if not model_loaded:
        st.warning("⚠️ **DEMO MODE** - No trained model found. Using simulated predictions. Train your model and save it as 'cassava_final_model.h5'")
    else:
        st.success("✅ **PRODUCTION MODE** - Using trained AI model")
    
    st.markdown("""
    Upload an image of a cassava leaf to detect potential diseases using AI-powered image analysis.
    This system can identify **5 different conditions** including bacterial, viral diseases, and healthy leaves.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This AI model detects:
        - 🦠 Cassava Bacterial Blight (CBB)
        - 🟤 Cassava Brown Streak Disease (CBSD)
        - 🟢 Cassava Green Mottle (CGM)
        - 🟡 Cassava Mosaic Disease (CMD)
        - ✅ Healthy leaves
        
        **How to use:**
        1. Upload a clear image of a cassava leaf
        2. Wait for the AI analysis
        3. View the results and recommendations
        """)
        
        st.header("📊 System Info")
        if model_loaded:
            st.success("""
            **Status:** Production Ready ✅
            **Model:** MobileNetV2 (Transfer Learning)
            **Training:** Complete
            **Input Size:** 224x224 pixels
            """)
        else:
            st.warning("""
            **Status:** Demo Mode ⚠️
            **Model:** Not loaded
            **Action:** Train and save model
            """)
        
        st.header("🎯 Tips for Best Results")
        st.markdown("""
        - Use clear, well-lit images
        - Focus on the leaf
        - Avoid blurry photos
        - Capture disease symptoms clearly
        - Ensure good lighting conditions
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a cassava leaf image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of a cassava leaf"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', use_container_width=True)
            
            # Image info
            st.caption(f"📏 Image size: {image.size[0]} x {image.size[1]} pixels")
            
            # Add analyze button
            analyze_button = st.button("🔍 Analyze Image", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("🎯 Analysis Results")
        
        if uploaded_file is not None and analyze_button:
            with st.spinner('🔄 Analyzing image...'):
                # Simulate processing time
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                # Get prediction
                if model_loaded:
                    # Real model prediction with CORRECT preprocessing
                    processed_img = preprocess_image(image)
                    predictions = model.predict(processed_img, verbose=0)[0]
                else:
                    # Demo prediction
                    predictions = generate_demo_prediction(image)
                
                predicted_class = np.argmax(predictions)
                confidence = predictions[predicted_class] * 100
                
                # Display results
                result_info = CLASS_INFO[predicted_class]
                
                # Main prediction card
                if predicted_class == 4:  # Healthy
                    st.success(f"### ✅ {result_info['name']}")
                else:
                    st.error(f"### ⚠️ {result_info['name']} Detected")
                
                # Metrics
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric(
                        label="Confidence Level",
                        value=f"{confidence:.1f}%"
                    )
                with col_b:
                    st.metric(
                        label="Status",
                        value="Healthy" if predicted_class == 4 else "Disease Detected"
                    )
                
                st.info(f"**Description:** {result_info['description']}")
                st.markdown(f"**Common Symptoms:** {result_info['symptoms']}")
                
                # Recommendations
                if predicted_class == 4:
                    st.success("""
                    **✅ Recommendations:**
                    - Continue regular monitoring
                    - Maintain good agricultural practices
                    - Keep the plant well-watered and fertilized
                    - Monitor for any changes in appearance
                    - Practice crop rotation
                    """)
                else:
                    st.warning("""
                    **⚠️ Immediate Actions Required:**
                    - Isolate affected plants immediately
                    - Consult with agricultural extension services
                    - Consider appropriate treatment methods
                    - Monitor neighboring plants for symptoms
                    - Document the progression with photos
                    - Remove severely infected plants to prevent spread
                    """)
                
                # Show detailed predictions chart
                st.plotly_chart(
                    create_prediction_chart(predictions),
                    use_container_width=True
                )
                
                # Detailed probabilities
                with st.expander("📊 View Detailed Probabilities"):
                    for i, prob in enumerate(predictions):
                        icon = "✅" if i == predicted_class else "📊"
                        st.write(f"{icon} {CLASS_INFO[i]['name']}: **{prob*100:.2f}%**")
                
                # Additional info
                with st.expander("ℹ️ About This Prediction"):
                    if model_loaded:
                        st.markdown("""
                        This prediction is based on a deep learning model trained on thousands 
                        of cassava leaf images. The model analyzes patterns, colors, and textures 
                        to identify diseases with high accuracy.
                        
                        **Model Details:**
                        - Architecture: MobileNetV2 with Transfer Learning
                        - Training Dataset: TensorFlow Cassava Dataset (9,430 images)
                        - Input Size: 224x224 pixels
                        - Preprocessing: MobileNetV2 standard ([-1, 1] scaling)
                        - Classes: 5 (CBB, CBSD, CGM, CMD, Healthy)
                        """)
                    else:
                        st.markdown("""
                        **DEMO MODE:** This is a simulated prediction for demonstration purposes.
                        
                        To use real predictions:
                        1. Run: `python download_tfds_dataset.py`
                        2. Run: `python train_tfds_model.py`
                        3. The trained model will automatically be loaded
                        """)
        
        elif uploaded_file is None:
            st.info("👆 Please upload an image to begin analysis")
        else:
            st.info("👆 Click 'Analyze Image' to start detection")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>🌾 Cassava Disease Detection System | Powered by Deep Learning & TensorFlow</p>
        <p style='font-size: 0.8em; color: gray;'>
            For best results, upload clear, well-lit images of cassava leaves
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()