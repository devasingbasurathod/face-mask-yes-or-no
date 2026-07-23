# pip install pillow

import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os
import gdown

# ---------------- Session State ----------------
if "open_camera" not in st.session_state:
    st.session_state.open_camera = False

# ---------------- Download Model ----------------
MODEL_PATH = "mask_final.keras"
FILE_ID = "186G_aPuf_yTq64fpkFJDADLf-gsA67_R"

if not os.path.exists(MODEL_PATH):
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    gdown.download(url, MODEL_PATH, quiet=False)

# ---------------- Load Model ----------------
model = load_model(MODEL_PATH)

# ---------------- Title ----------------
st.title("😷 Face Mask Detection")

# ---------------- Upload Image ----------------
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    st.image(uploaded_file)

    img = Image.open(uploaded_file)
    img = img.resize((128, 128))

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)

    prob = prediction[0][0]

    if prob > 0.5:
        st.success(f"WITHOUT Mask ❌😷 ({prob:.2%})")
    else:
        st.success(f"WITH Mask ✅😷 ({(1-prob):.2%})")

# ---------------- Camera Buttons ----------------
col1, col2 = st.columns(2)

with col1:
    if st.button("📸 Open Camera"):
        st.session_state.open_camera = True

with col2:
    if st.button("❌ Close Camera"):
        st.session_state.open_camera = False

# ---------------- Camera ----------------
if st.session_state.open_camera:

    camera_image = st.camera_input("Click Photo")

    if camera_image is not None:

        img = Image.open(camera_image)
        img = img.resize((128, 128))

        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)

        prob = prediction[0][0]

        if prob > 0.5:
            st.success(f"WITHOUT Mask ❌😷 ({prob:.2%})")
        else:
            st.success(f"WITH Mask ✅😷 ({(1-prob):.2%})")

        st.session_state.open_camera = False
