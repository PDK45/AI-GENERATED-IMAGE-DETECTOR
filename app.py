import streamlit as st
import os
from utils import load_model, predict_image, ensure_dirs
from PIL import Image

st.set_page_config(page_title="AI Gen Detector", layout="centered")
st.title("AI Gen Detector (CNN + RNN)")

ensure_dirs()

st.header("Predict Image")
uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_column_width=True)

    if st.button("Predict"):
        # Load model
        model = load_model("models/best_model.pth")

        # Save temporarily to pass to predict function
        tmp_path = "outputs/tmp_input.jpg"
        img.save(tmp_path)

        # Make prediction
        pred, probs = predict_image(model, tmp_path)
        labels = ['Artificial','Deepfake','Real']

        # Display results
        st.subheader("Prediction Result:")
        st.write(f"**Class:** {labels[pred]}")
        st.write("**Confidence:**")
        for i, lab in enumerate(labels):
            st.write(f"- {lab}: {probs[i]*100:.2f}%")

        # Clean up temp file
        os.remove(tmp_path)
