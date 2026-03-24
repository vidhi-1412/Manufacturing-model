import streamlit as st
from transformers import pipeline
from diffusers import StableDiffusionPipeline
import chromadb

st.title("Multimodal Manufacturing Creator")

prompt = st.text_input("Enter manufacturing product idea:")

if st.button("Generate"):

    st.info("Generating product description...")

    # TEXT GENERATION
    generator = pipeline("text-generation", model="gpt2")
    result = generator(prompt, max_length=200)
    description = result[0]["generated_text"]

    st.subheader("Product Description")
    st.write(description)

    # IMAGE GENERATION
    st.info("Generating prototype image...")
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    pipe = pipe.to("cpu")
    image = pipe(prompt).images[0]

    st.image(image, caption="Generated Prototype")

    # VECTOR DATABASE
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="manufacturing_projects")
    collection.add(documents=[description], ids=["1"])

    st.success("Data stored in Vector Database")