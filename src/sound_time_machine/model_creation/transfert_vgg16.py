from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models

from sound_time_machine.params import *

def create_transfert_vgg16():

    base = VGG16(weights="imagenet", include_top=False, input_shape=INPUT_SHAPE)
    base.trainable = False  # freeze the base for initial training

    model = models.Sequential([
        base,
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(len(TARGET_DECADES), activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
        )
    return model
