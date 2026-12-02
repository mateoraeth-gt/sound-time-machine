# Data

import pandas as pd
import numpy as np
import joblib

# Deep Learning

from keras import Sequential, Input, layers
import numpy as np
from keras.callbacks import EarlyStopping


# Baseline model

def initialize_first_model():

    '''
    Model architecture and compiling
    '''

    model = Sequential([
<<<<<<< HEAD
        Input(shape=(128,1292,1)),
=======
        Input(shape=(128, 1292, 1)),
>>>>>>> master
        layers.Conv2D(8, (4,4), activation='relu', padding='same'),
        layers.MaxPool2D(pool_size=(2,2)),
        layers.Conv2D(16, (3,3), activation='relu'),
        layers.MaxPool2D(pool_size=(2,2)),
        layers.Flatten(),
        layers.Dense(10, activation='relu'),
        layers.Dense(12, activation='softmax')
    ]
    )

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model


def model_fit(model, X, y):

    es = EarlyStopping(patience=30, restore_best_weights=True)

    return model.fit(
        x=X,
        y=y,
        batch_size=1,
        epochs=10,
        verbose=1
        )


def model_accuracy(model, X, y):
    return f'Accuracy: {model.evaluate(X, y)[1]}'


def load_model(model_path):
    """Load a model from a given path."""

    return joblib.load(model_path)
