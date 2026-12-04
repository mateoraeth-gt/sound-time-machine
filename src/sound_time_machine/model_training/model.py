# Data

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Deep Learning

from keras import Sequential, Input, layers
import numpy as np
from keras.callbacks import EarlyStopping


# Meta evaluation functions

def meta_eval_train(model, X_train, y_train, *, plot_loss=False, show_accuracy=False):
    history = model_fit(model, X_train, y_train)
    if plot_loss:
        plot_train_loss(history)
    if show_accuracy:
        plot_accuracy(history)



# Baseline model

def initialize_first_model():

    '''
    Model architecture and compiling
    '''

    model = Sequential([
        Input(shape=(128, 1292, 1)),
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


def model_fit(model, X, y, *, epochs: int = 1, batch_size: int = 1):

    es = EarlyStopping(patience=30, restore_best_weights=True)

    return model.fit(
        x=X,
        y=y,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1
        )


def model_accuracy(model, X, y):
    return f'Accuracy: {model.evaluate(X, y)[1]}'



def plot_train_loss(history):

    plt.plot(history.history['loss'])
    plt.title('Train loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.show()


def plot_accuracy(history):

    plt.plot(history.history['accuracy'])
    plt.title('Train Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.show()
