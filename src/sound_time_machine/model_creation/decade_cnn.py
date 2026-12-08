from keras import Sequential, Input, layers
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense

import tensorflow as tf
from keras import layers, models

from sound_time_machine.params import *
from sound_time_machine.model_creation.utils import *


def build_decade_cnn_01(target: str = TARGET, input_shape=INPUT_SHAPE):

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


def build_cpu_decade_cnn(target: str = TARGET_GENRE, input_shape=INPUT_SHAPE):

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
