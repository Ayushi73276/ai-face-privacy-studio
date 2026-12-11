import io
import streamlit as st
import numpy as np
from PIL import Image
from src.detector import FaceDetector
from src.filters import apply_gaussian_blur, apply_pixelation, draw_detection_boxes

st.set_page_config(page_title="AI Face Blur & Privacy Studio", page_icon="🕶️", layout="wide")

st.title("🕶️ AI Smart Face Blur & Privacy Studio")
st.write("Automated **Computer Vision** tool that detects human faces and applies real-time **Gaussian Blur** or **Mosaic Pixelation** for privacy protection.")

# Sidebar Controls
st.sidebar.header("⚙️ Privacy Controls")
filter_mode = st.sidebar.radio(
    "Select Filter Mode:",
    ["Gaussian Privacy Blur", "Mosaic Pixelation", "Show Face Detection Boxes Only"]
)
blur_strength = st.sidebar.slider("Blur / Pixelation Strength", min_value=15, max_value=99, value=55, step=4)
sensitivity = st.sidebar.slider("Detection Sensitivity (Neighbors)", min_value=3, max_value=9, value=5)

uploaded_img = st.file_uploader("📸 Upload a Photo (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded_img is not None:
    pil_img = Image.open(uploaded_img).convert("RGB")
    rgb_array = np.array(pil_img)

    detector = FaceDetector(min_neighbors=sensitivity)
    faces = detector.detect_faces(rgb_array)

    if filter_mode == "Gaussian Privacy Blur":
        processed = apply_gaussian_blur(rgb_array, faces, intensity=blur_strength)
    elif filter_mode == "Mosaic Pixelation":
        blocks = max(6, 26 - (blur_strength // 4))
        processed = apply_pixelation(rgb_array, faces, blocks=blocks)
    else:
        processed = draw_detection_boxes(rgb_array, faces)

    # Metrics Bar
    m1, m2, m3 = st.columns(3)
    m1.metric("Faces Detected", len(faces))
    m2.metric("Image Resolution", f"{rgb_array.shape[1]} x {rgb_array.shape[0]}")
    m3.metric("Active Privacy Mode", filter_mode.split()[0])

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Image")
        st.image(rgb_array, use_container_width=True)
    with c2:
        st.subheader("Processed Privacy Output")
        st.image(processed, use_container_width=True)

    # Download Processed Image
    out_pil = Image.fromarray(processed)
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    st.download_button(
        label="⬇️ Download Protected Image (PNG)",
        data=buf.getvalue(),
        file_name="privacy_protected_image.png",
        mime="image/png",
        use_container_width=True
    )
else:
    st.info("👆 Upload any portrait or group photo above to automatically detect and anonymize faces!")
    