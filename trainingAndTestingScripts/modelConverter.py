import os 
import tensorflow as tf 
import coremltools as ct
import shutil
import json  


# file paths 
INPUT_MODEL_PATH = "models/model2_mnv2.keras"
MODEL_LABELS = "models/labels/model2_mnv2_labels.json"
MODEL_STATS = "models/modelStats/model2_mnv2_stats.txt"
OUTPUT_MODEL_PATH = "iosModel/model2_mnv2.mlpackage"

# ensure destination directory exists 
output_dir = os.path.dirname(OUTPUT_MODEL_PATH)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# loading model
print("loading model") 
base_model = tf.keras.models.load_model(INPUT_MODEL_PATH)

inputs = tf.keras.Input(shape=(224, 224, 3), name="input_1")
outputs = base_model(inputs)
model = tf.keras.Model(inputs, outputs)

#processing labels
with open (MODEL_LABELS, 'r') as f:
    labels_dict = json.load(f)
labels_list = [labels_dict[str(i)] for i in range(len(labels_dict))]

model = ct.convert(
    model,
    source="tensorflow", 
    convert_to="mlprogram",
    classifier_config=ct.ClassifierConfig(labels_list),
    inputs=[ct.ImageType(shape=(1, 224, 224, 3), scale=1/127.5, bias=[-1,-1,-1])]
    )

# save converted model to specialized folder
print("saving and copying supporting files") 
model.save(OUTPUT_MODEL_PATH)

#copying labels and stats to new directory
shutil.copy2(MODEL_LABELS, output_dir)
shutil.copy2(MODEL_STATS, output_dir)

print("***Done***")
