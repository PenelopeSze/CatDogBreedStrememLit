import streamlit as st
from fastai.vision.all import *

import pathlib
import platform
import sys

BREED_NAMES = [ "Abyssinian", "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle", "Bengal", "Birman", "Bombay", "Boxer", "British Shorthair", "Chihuahua", "Egyptian Mau", "English Cocker Spaniel", "English Setter", "German Shorthaired", "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger", "Maine Coon", "Miniature Pinscher", "Newfoundland", "Persian", "Pomeranian", "Pug", "Ragdoll", "Russian Blue", "Saint Bernard", "Samoyed", "Scottish Terrier", "Shiba Inu", "Siamese", "Sphynx", "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier" ]
def format_breed(raw_pred):
    try:
        idx = int(str(raw_pred))
        if 0 <= idx < len(BREED_NAMES):
            return BREED_NAMES[idx]
    except ValueError:
        pass
    return str(raw_pred).replace("_", " ").title()

sys.modules["pathlib._local"] = pathlib

if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath

st.title("Cat and Dog Breed Classifier")
st.write("Upload photo of cat and dog to find out the breed")

def extract_breed(file_path):
    return None

model = load_learner("cat_dog_breed_model.pkl")

upload_file = st.file_uploader("Upload file", type=["jpg", "png", "jpeg"])
if upload_file is not None:
    img = PILImage.create(upload_file)

    st.image(img, caption="Uploaded image", width='content')

    pred, pred_index, probs = model.predict(img) # model.predict always returns pred, pred_index and probs
    confidence = probs[pred_index].item() * 100

    st.success(f"Predicted Breed {pred} with {confidence}%")

