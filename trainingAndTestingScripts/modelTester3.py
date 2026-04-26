import numpy as np 
import tensorflow as tf 
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import json

custom_objects = {'preprocess_input': preprocess_input}
MODEL_PATH = "models/model2_mnv2.keras"
LABELS_PATH = "models/labels/model2_mnv2_labels.json"
TEST_IMAGE_PATH = "dataset/segmented/Strawberry___healthy/0cb1928d-bed3-4bb7-8c08-35848eb0f7e8___RS_HL 1718_final_masked.jpg"
IMAGE_SIZE = 224

# load model 
model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)

with open(LABELS_PATH, 'r') as f:
    class_names = {int(k): v for k, v in json.load(f).items()}

# function to scan test image 
def scan_image(image_path, target_size=(IMAGE_SIZE)):
    img = image.load_img(image_path, target_size)

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)
    predictions = model.predict(img_array, verbose=0)[0]

    top_predictions = np.argsort(predictions)[-4:][::-1]

    results = []
    for idx in top_predictions:
        results.append({
            "species": class_names[idx],
            "confidence": predictions[idx]
        })

    return results 

# print out results of model 
print("*****Result*****")
top_results = scan_image(TEST_IMAGE_PATH)
for i, res in enumerate(top_results):
    prefix = "Rank 1 Match: " if i==0 else f"Rank {i+3}:"
    print(f"Rank {i+1}: {res['species']} ({res['confidence']:.2%})")

