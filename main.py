import cv2
import numpy as np 
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image 

#tensorflow.keras = lots of pretrained ML models 
#mobilenet_v2 = lightweight model, convolutional neural network( allows to look at images and classify them into categories)

def load_model():
    model = MobileNetV2(weights='imagenet') 
    return model 

def preprocess_image(image):
    img= np.array(image)
    img = cv2.resize(img, (224, 224)) #224x224 size, may lose some details
    img = preprocess_input(img) #preprocess the image to be compatible with the model
    img = np.expand_dims(img, axis = 0) #takes single img, converts it into a batch of 1 image, model expects batch of images
    return img

def classify_image(model, image):
    try: 
        preprocessed_img = preprocess_image(image)
        predictions = model.predict(preprocessed_img)
        decoded_predictions = decode_predictions(predictions, top=3)[0] #[0] = grabs the first image in batch, top=3 = returns the top 3 predictions
        #takes the numeric predictions ction made by mobilenet_v2 and converts them into human-readable labels
        
        return decoded_predictions
    except Exception as e:
        st.error(f"Error during image classification: {e}")
        return None

def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼", layout = "centered")
    st.title("AI Image Classifier")
    st.write("Upload an image, and let AI classify it for you!")

    @st.cache_resource
    def load_cache_model():
        return load_model() #caching the model so it doesn't reload every time the user uploads a new image

    model = load_cache_model()

    uploaded_file = st.file_uploader("Choose an image", type = ["jpg", "png"])

    if uploaded_file is not None: 
        image = st.image(
            uploaded_file, caption="Uploaded Image", use_container_width=True #displays the uploaded image
        )
        btn = st.button("Classify Image")
        if btn:
            with st.spinner("Analyzing..."): #loading icon
                image = Image.open(uploaded_file)
                predictions = classify_image(model,image)

                if predictions:
                    st.subheader("Predictions:")
                    for _, label,score in predictions:
                        st.write(f"**{label}**: {score:.2%}") #.2% = converts to percentage w 2dp



if __name__ == "__main__":
    main()