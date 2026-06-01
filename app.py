import streamlit as st
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image
import os

# Page title
st.set_page_config(
    page_title="Text to Image Generator",
    page_icon="🎨",
    layout="centered"
)

st.title("🎨 AI Text-to-Image Generator")
st.write("Generate images using Stable Diffusion")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

st.info(
    "Loading the model may take a few minutes the first time. "
    + ("GPU detected, loading will be faster." if device != "cpu" else "No GPU detected, CPU mode can be slow.")
)

# Load model only once
@st.cache_resource
def load_model(device):

    model_id = "runwayml/stable-diffusion-v1-5"
    load_kwargs = {
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32
    }

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        **load_kwargs
    )

    pipe = pipe.to(device)

    return pipe

with st.spinner(f"Loading Stable Diffusion model on {device}... this may take several minutes."):
    pipe = load_model(device)

st.markdown(f"**Compute device:** `{device}`")

# User input
prompt = st.text_area(
    "Enter your image description",
    placeholder="A futuristic city at sunset"
)

num_steps = st.slider(
    "Inference Steps",
    min_value=10,
    max_value=50,
    value=25
)

generate_btn = st.button("Generate Image")

if generate_btn:

    if prompt.strip() == "":
        st.warning("Please enter a prompt.")
    else:

        with st.spinner("Generating image..."):

            image = pipe(
                prompt,
                num_inference_steps=num_steps
            ).images[0]

            os.makedirs("generated_images", exist_ok=True)

            image_path = "generated_images/output.png"

            image.save(image_path)

        st.success("Image Generated Successfully!")

        st.image(
            image,
            caption="Generated Image",
            use_container_width=True
        )

        with open(image_path, "rb") as file:
            st.download_button(
                label="Download Image",
                data=file,
                file_name="generated_image.png",
                mime="image/png"
            )