import cv2
import numpy as np 
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    mobilenet_v2,
    preprocess_input,
    decode_predictions
)
from PIL import Image 

#tensorflow.keras = lots of pretrained ML models 
#mobilenet_v2 = lightweight model, convolutional neural network( allows to look at images and classify them into categories)

def load_model():
    model = mobilenet_v2(weights='imagenet') 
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