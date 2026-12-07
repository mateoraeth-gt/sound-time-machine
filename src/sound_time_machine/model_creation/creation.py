from keras import Sequential, Input, layers
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, LSTM, Dropout

import tensorflow as tf
from keras import layers, models

from sound_time_machine.params import *

# Baseline model
# INPUT_SHAPE, INPUT_SHAPE_30S et INPUT_SHAPE_5S, MP3_INPUT_SHAPE, SPECTROGRAM_INPUT_SHAPE sont dans params.py


def last_layer(target: str = TARGET, *, only_safe_genres=False, only_safe_decades=False):
    """Last Layer is e Dense layer with correct final dimension
    It depends on the target and also on if we use safe target or not."""
    if target == TARGET_GENRE:
        if only_safe_genres:
            return Dense(len(SAFE_GENRES), activation='softmax')
        else:
            return Dense(len(TARGET_GENRES), activation='softmax')

    elif target == TARGET_DECADE:
        if only_safe_decades:
            return Dense(len(SAFE_DECADES), activation='softmax')
        else:
            return Dense(len(TARGET_DECADES), activation='softmax')

    elif target == TARGET_YEAR:
        return Dense(1, activation='relu')

    raise "Unsupported Target"


def initialize_first_model(target: str = TARGET, input_shape=INPUT_SHAPE, input: str = MP3):
    '''
    Model architecture and compiling
    input_shape : INPUT_SHAPE_30S (30 s) ou INPUT_SHAPE_5S (5 s), INPUT_SHAPE par défaut
    '''

    input_shape = MP3_INPUT_SHAPE if input == MP3 else SPECTROGRAM_INPUT_SHAPE

    model = Sequential([
        Input(shape=input_shape),
        Conv2D(8, (4,4), activation='relu', padding='same'),
        MaxPool2D(pool_size=(2,2)),
        Conv2D(16, (3,3), activation='relu'),
        MaxPool2D(pool_size=(2,2)),
        Flatten(),
        Dense(10, activation='relu'),
        last_layer(target)
    ]
    )

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model

def create_RNN_01(target: str = TARGET, input_shape=INPUT_SHAPE, input: str = MP3):

    input_shape = MP3_INPUT_SHAPE if input == MP3 else SPECTROGRAM_INPUT_SHAPE

    # Architecture from https://towardsdatascience.com/recurrent-neural-nets-for-audio-classification-81cb62327990/
    model = Sequential([
        LSTM(128,input_shape=input_shape[:-1]),
        Dropout(0.2),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(48, activation='relu'),
        Dropout(0.4),
        Dense(24, activation='softmax'),
        last_layer(target)
        ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return model

def build_decade_cnn_01(target: str = TARGET, input_shape=INPUT_SHAPE, input: str = MP3):

    input_shape = MP3_INPUT_SHAPE if input == MP3 else SPECTROGRAM_INPUT_SHAPE

    model = Sequential([
        Input(shape=input_shape),
        Conv2D(8, (4,4), activation='relu', padding='same'),
        MaxPool2D(pool_size=(2,2)),
        Conv2D(16, (3,3), activation='relu'),
        MaxPool2D(pool_size=(2,2)),
        Flatten(),
        Dense(10, activation='relu'),
        last_layer(target)
    ]
    )

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return model


def build_cpu_decade_cnn(target: str = TARGET_GENRE, input: str = MP3):
    input_shape = MP3_INPUT_SHAPE if input == MP3 else SPECTROGRAM_INPUT_SHAPE

    inputs = layers.Input(shape=input_shape)

    # Initial standard conv to capture raw frequency/time edges
    x = layers.Conv2D(32, (3, 3), strides=(2, 2), padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Fast Separable Conv Blocks (MobileNet-style)
    for filters in (64, 128, 256):
        x = layers.SeparableConv2D(filters, (3, 3), padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.2)(x)

    # Lightweight classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = last_layer(target)(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
