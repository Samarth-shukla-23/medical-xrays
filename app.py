from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import numpy as np

from PIL import Image
from torchvision import models, transforms

# Page configuration
st.set_page_config(
    page_title="LUNG-AI",
    page_icon="🫁",
    layout="centered"
)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

MODEL_PATH = str(Path(__file__).parent / "model" / "resnet18_aug.pt")

@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model

# Application interface
st.title("🫁 LUNG-AI")
st.caption("Chest X-ray Classification | Educational ML Project")

st.warning(
    "Educational and research demonstration only. "
    "Not intended for medical diagnosis or treatment. "
    "The model was trained on children's X-rays from one source. "
    "In its test evaluation, it incorrectly flagged 36% of normal "
    "images as pneumonia."
)

uploaded_file = st.file_uploader(
    "Upload a chest X-ray",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded X-ray", width=350)

    if st.button("Analyze X-ray"):

        with st.spinner("Analyzing image..."):

            model = load_model()
            x = transform(image).unsqueeze(0)

            with torch.no_grad():
                output = model(x)
                scores = output.softmax(dim=1)[0]

            pneumonia_score = scores[1].item()

            if pneumonia_score >= 0.5:
                label = "PNEUMONIA"
            else:
                label = "NORMAL"

        st.subheader(f"Model output: {label}")

        st.write(
            f"Pneumonia score: {pneumonia_score:.2f}"
        )

        st.caption(
            "This is an uncalibrated model score, "
            "not a probability of disease."
        )
