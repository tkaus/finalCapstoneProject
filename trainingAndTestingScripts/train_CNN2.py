import os 
import numpy as np 
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd 
from sklearn.model_selection import train_test_split 

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import MobileNetV2 
from tensorflow.keras.applications.mobilenet import preprocess_input
from PIL import Image
import imgaug.augmenters as iaa 
import json 

#dataset file paths 
DATASET_PATH = "dataset/segmented/"

#model name 
MODEL_NAME = "model2_mnv2"

#model file paths 
MODEL_DIR = "models/"
LABELS_DIR = "models/labels/"
STATS_DIR = "models/modelStats/"

#always remember to check image size 
IMAGE_SIZE = 224

TEST_FRACTION = 0.2
VAL_FRACTION = 0.15 
EPOCHS = 10

#always remember to check batch size
BATCH_SIZE = 32

RANDOM_SEED = 42

#ensuring directories exist
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

ensure_dir(MODEL_DIR)
ensure_dir(LABELS_DIR)
ensure_dir(STATS_DIR)


#loading all data 
filepaths = []
labels=[]
for klass in sorted(os.listdir(DATASET_PATH)):
    klass_path = os.path.join(DATASET_PATH, klass)
    if os.path.isdir(klass_path):
        for f in os.listdir(klass_path):
            if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                filepaths.append(os.path.join(klass, f))
                labels.append(klass)

df = pd.DataFrame({'filename': filepaths, 'class': labels})

#splits data into 85 for Train/Val and 15% for final test 
train_val_df, test_df = train_test_split(
    df, 
    test_size=0.15,
    stratify=df['class'],
    random_state=RANDOM_SEED
)

# take 20% of train data for validation data 
train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.2,
    stratify = train_val_df['class'],
    random_state = RANDOM_SEED
)

train_data_gen = ImageDataGenerator(
    preprocessing_function = preprocess_input,
    rotation_range = 40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
)

#loading Training set 
train_dataset = train_data_gen.flow_from_dataframe(
    dataframe=train_df, 
    directory=DATASET_PATH,
    x_col='filename',
    y_col='class', 
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
)

test_data_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

#Validation Training set 
val_dataset = test_data_gen.flow_from_dataframe(
    dataframe=val_df, 
    directory=DATASET_PATH, 
    x_col='filename',
    y_col='class',
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    # classes = class_names,
    class_mode='categorical',
)

# loading test data 
test_dataset = test_data_gen.flow_from_dataframe(
    test_df,
    directory = DATASET_PATH,
    x_col='filename',
    y_col='class',
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

#reduce learning rate 
reduceLR = tf.keras.callbacks.ReduceLROnPlateau (
    monitor = "val_loss",
    factor=0.2,
    patience=6,
    verbose=1,
    min_lr=1e-5
)

# early stopping logic 
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

def build_cnn(input_shape, num_classes):
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)

    base_model.trainable = False
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    model = models.Sequential([
        layers.Input(shape=input_shape),
        base_model,
        layers.GlobalMaxPooling2D(),
        # for tuning, set dropout to between 0.2 to 0.5
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')

    ])


    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        # optimizer = "adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model 

train_data = train_dataset


#build model 
input_shape = (IMAGE_SIZE, IMAGE_SIZE, 3) 
num_classes = len(train_dataset.class_indices)

model = build_cnn(input_shape, num_classes)
model.summary()
steps = train_dataset.samples  // BATCH_SIZE

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data = val_dataset,
    callbacks=[reduceLR, early_stop]
)

#final model evaluation 
test_data = test_dataset
test_data_steps = test_dataset.samples // BATCH_SIZE

print("Evaluating data on test set...")
test_loss, test_acc = model.evaluate(test_data, steps=test_data_steps, verbose=0)
print(f"Test loss: {test_loss:.4}")
print(f"Test accuracy: {test_acc:.4f}")

#saving model to disc 
model_path = os.path.join(MODEL_DIR, f"{MODEL_NAME}.keras")
print("\nSaving model to ", model_path)
model.save(model_path)

#save labels to JSON file 
labels = train_dataset.class_indices
labels_mapped = {v: k for k, v in labels.items()}

label_path = os.path.join(LABELS_DIR, f"{MODEL_NAME}_labels.json")
with open(label_path, "w") as f:
    json.dump(labels_mapped, f)
print(f"Labels saved to: {label_path}")

print("*******Model Training Complete.*******")

#saving model statistics to directory 
stats_path = os.path.join(STATS_DIR, f"{MODEL_NAME}_stats.txt")

with open(stats_path, "w") as f:
    f.write(f"Model Name: {MODEL_NAME}\n")
    f.write(f"Epochs: {EPOCHS}\n")
    f.write(f"Batch Size: {BATCH_SIZE}\n")
    f.write(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}\n")
    f.write("-" * 30 + "\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_acc:.4f}\n")

print(f"Statistics saved to: {stats_path}")

