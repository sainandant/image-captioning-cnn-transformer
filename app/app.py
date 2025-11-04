import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
from captioner.inference import generate
from captioner.models import Captioner
from captioner.data import Vocab
from transformers import BlipProcessor, BlipForConditionalGeneration

# ---------------------------
# Streamlit Configuration
# ---------------------------
st.set_page_config(
    page_title="🖼️ Image Captioning App",
    layout="centered",
    page_icon="🤖"
)

st.title("🖼️ Image Captioning using CNN + Transformer")
st.write("Generate meaningful captions for your images using Deep Learning.")

# ---------------------------
# Load Models
# ---------------------------
@st.cache_resource
def load_baseline_model():
    """Load a pretrained BLIP model for quick demo."""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return model, processor

@st.cache_resource
def load_custom_model():
    """Load your trained CNN+Transformer model."""
    ckpt = torch.load("experiments/runs/best.pt", map_location="cpu")
    vocab = Vocab.from_state_dict(ckpt['vocab'])
    model = Captioner(vocab_size=len(vocab))
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, vocab

# ---------------------------
# Helper Functions
# ---------------------------
def preprocess_image(image: Image.Image):
    """Transform image for custom model (ResNet encoder)."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    return transform(image).unsqueeze(0)  # (1,3,224,224)

# ---------------------------
# Streamlit UI
# ---------------------------
st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio(
    "Select Model",
    ["Baseline (Pretrained BLIP)"],
    index=0
)

st.write("### Upload an Image")
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🪄 Generate Caption"):
        with st.spinner("Generating caption..."):
            if mode == "Baseline (Pretrained BLIP)":
                model, processor = load_baseline_model()
                inputs = processor(image, return_tensors="pt")
                out = model.generate(**inputs, max_new_tokens=30)
                caption = processor.decode(out[0], skip_special_tokens=True)

            else:  # Custom CNN + Transformer
                model, vocab = load_custom_model()
                tensor = preprocess_image(image)
                caption = generate(model, tensor, vocab, beam_size=5, max_len=30)

        st.success("**Generated Caption:**")
        st.markdown(f"> {caption}")

        # Optional Download Button
        st.download_button(
            label="Download Caption",
            data=caption,
            file_name="caption.txt",
            mime="text/plain"
        )

else:
    st.info("👆 Upload an image to get started.")

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit, PyTorch, and Transformers.")
