import time
import streamlit as st
import numpy as np
from PIL import Image
import urllib.request
from utils import *


html_temp = '''
  <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; margin-top: -50px">
    <div style="display: flex; flex-direction: row; align-items: center; justify-content: center;">
     <center><h1 style="color: #000; font-size: 50px;"><span style="color: #0e7d73">Smart </span>Garbage</h1></center>
    </div>
    <div style="margin-top: -20px">
    <img src="https://i.postimg.cc/W3Lx45QB/Waste-management-pana.png" style="width: 400px;">
    </div>  
  </div>
'''

st.markdown(html_temp, unsafe_allow_html=True)

labels = gen_labels()

st.markdown(html_temp, unsafe_allow_html=True)

opt = st.selectbox(
    "How do you want to upload the image for classification?\n",
    ('Please Select', 'Upload image via link', 'Upload image from device')
)

image = None

# ---------------- IMAGE INPUT ----------------
if opt == 'Upload image from device':
    file = st.file_uploader('Select', type=['jpg', 'png', 'jpeg'])
    if file is not None:
        image = Image.open(file)

elif opt == 'Upload image via link':
    img_url = st.text_input('Enter the Image Address')
    if img_url:
        try:
            image = Image.open(urllib.request.urlopen(img_url))
        except:
            st.error("Please enter a valid image URL")

# ---------------- MODEL LOAD (DO ONCE) ----------------
@st.cache_resource
def load_model():
    model = model_arc()
    model.load_weights("./weights/modelnew.h5")
    return model

model = load_model()

# ---------------- PREDICTION ----------------
if image is not None:
    st.image(image, width=300, caption='Uploaded Image')

    if st.button('Predict'):
        img = preprocess(image)

        prediction = model.predict(img[np.newaxis, ...])
        result = labels[np.argmax(prediction)]

        st.success(f'Classified as: {result}')
