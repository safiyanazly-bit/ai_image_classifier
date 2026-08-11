# AI Image Classifier

A Streamlit web app that classifies uploaded images using MobileNetV2, a pretrained convolutional neural network — upload an image and get the top 3 predicted labels with confidence scores.

This was a learning project to practice working with pretrained computer vision models and building a simple ML-powered UI, built by following [this tutorial](https://youtu.be/XZdY15sHUa8?t=1449).

## What it does

1. Upload a JPG or PNG image
2. Click "Classify Image"
3. The app preprocesses the image and runs it through MobileNetV2
4. Get back the top 3 predicted labels, each with a confidence percentage

## Tech stack

- **Streamlit** — web app UI
- **TensorFlow / Keras** — pretrained MobileNetV2 model (trained on ImageNet)
- **OpenCV** — image resizing/preprocessing
- **Pillow (PIL)** — image handling
- **uv** — Python package/dependency management


## What I learned

- Using a pretrained CNN (MobileNetV2) for image classification instead of training a model from scratch
- Preprocessing images (resizing, normalizing, batching) to match what a model expects as input
- Caching an expensive resource (the model) in Streamlit with `@st.cache_resource` so it doesn't reload on every interaction
- Decoding raw model output into human-readable labels and confidence scores

## Possible next steps

- Let users compare predictions across multiple pretrained models
- Show a preview of what the model "sees" (e.g. Grad-CAM heatmap)
- Support drag-and-drop or camera input
