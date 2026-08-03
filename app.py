import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import time

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Multi-Model Waste Classifier",
    page_icon="♻️",
    layout="wide"
)

st.title("Smart Waste Classification and Recycling Monitoring System")
st.write("Upload an image to compare predictions, confidence scores, and latency across **ResNet-50**, **EfficientNet-B4**, and **MobileNetV3**.")

# --- 2. Define Classes and Image Preprocessing ---
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3. Load Models with Caching ---
@st.cache_resource
def load_models():
    # Load models on CPU for web app compatibility
    device = torch.device('cpu')
    
    # Pass weights_only=False to allow full model objects to load
    resnet = torch.load('resnet50_full_model.pth', map_location=device, weights_only=False)
    efficientnet = torch.load('efficientnet_b4_full_model.pth', map_location=device, weights_only=False)
    mobilenet = torch.load('mobilenet_v3_full_model.pth', map_location=device, weights_only=False)
    
    resnet.eval()
    efficientnet.eval()
    mobilenet.eval()
    
    return resnet, efficientnet, mobilenet

# Load models once
try:
    resnet_model, effnet_model, mobilenet_model = load_models()
    st.sidebar.success("✅ All 3 models loaded successfully!")
except Exception as e:
    st.sidebar.error(f"⚠️ Error loading models: {e}")
    st.stop()

# --- 4. Prediction Helper Function ---
def predict(model, img_tensor):
    start_time = time.time()
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    inference_time = (time.time() - start_time) * 1000  # Convert to ms
    
    top_prob, top_catid = torch.max(probabilities, 0)
    predicted_label = class_names[top_catid]
    confidence = top_prob.item() * 100
    
    all_probs = {class_names[i]: float(probabilities[i] * 100) for i in range(len(class_names))}
    return predicted_label, confidence, inference_time, all_probs

# --- 5. User Interface ---
uploaded_file = st.sidebar.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    # Grid Layout: Left side image, Right side predictions
    col_img, col_preds = st.columns([1, 2])
    
    with col_img:
        st.subheader("Uploaded Image")
        st.image(image, use_column_width=True)
    
    # Process Image Tensor
    img_tensor = transform(image).unsqueeze(0)
    
    # Run Inference across all models
    res_label, res_conf, res_time, res_probs = predict(resnet_model, img_tensor)
    eff_label, eff_conf, eff_time, eff_probs = predict(effnet_model, img_tensor)
    mob_label, mob_conf, mob_time, mob_probs = predict(mobilenet_model, img_tensor)
    
    with col_preds:
        st.subheader("🤖 Model Inference Results")
        
        m_col1, m_col2, m_col3 = st.columns(3)
        
        with m_col1:
            st.markdown("### ResNet-50")
            st.metric("Predicted", res_label.capitalize())
            st.metric("Confidence", f"{res_conf:.2f}%")
            st.caption(f"⚡ Latency: {res_time:.1f} ms")
            st.bar_chart(pd.Series(res_probs))

        with m_col2:
            st.markdown("### EfficientNet-B4")
            st.metric("Predicted", eff_label.capitalize())
            st.metric("Confidence", f"{eff_conf:.2f}%")
            st.caption(f"⚡ Latency: {eff_time:.1f} ms")
            st.bar_chart(pd.Series(eff_probs))

        with m_col3:
            st.markdown("### MobileNetV3")
            st.metric("Predicted", mob_label.capitalize())
            st.metric("Confidence", f"{mob_conf:.2f}%")
            st.caption(f"⚡ Latency: {mob_time:.1f} ms")
            st.bar_chart(pd.Series(mob_probs))

    st.markdown("---")
    
    # --- 6. Side-by-Side Comparison Summary Table ---
    st.subheader("📊 Side-by-Side Performance Comparison")
    
    comparison_df = pd.DataFrame({
        "Model": ["ResNet-50", "EfficientNet-B4", "MobileNetV3"],
        "Top Prediction": [res_label.capitalize(), eff_label.capitalize(), mob_label.capitalize()],
        "Confidence Score (%)": [f"{res_conf:.2f}%", f"{eff_conf:.2f}%", f"{mob_conf:.2f}%"],
        "Inference Speed (ms)": [f"{res_time:.2f} ms", f"{eff_time:.2f} ms", f"{mob_time:.2f} ms"],
        "Best Architectural Focus": ["Robust feature extraction", "Highest feature capacity", "Ultra-fast / Edge deployment"]
    })
    
    st.dataframe(comparison_df, use_container_width=True)

else:
    st.info("👈 Please upload an image from the sidebar to test all 3 models.")