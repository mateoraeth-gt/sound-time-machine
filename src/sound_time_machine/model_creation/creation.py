from keras import Sequential, Input, layers
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, LSTM, Dropout
from keras.optimizers import Adam

from sound_time_machine.params import *

# Baseline model
# INPUT_SHAPE, INPUT_SHAPE_30S et INPUT_SHAPE_5S sont dans params.py

def create_optimizer(*, learning_rate=0.01):
    return Adam(learning_rate=learning_rate)


def last_layer(target=TARGET, *, only_safe_genres=False):
    if target == TARGET_GENRE:
        if only_safe_genres:
            return Dense(10, activation='softmax')
        else:
            return Dense(12, activation='softmax')
    elif target == TARGET_DECADE:
        return Dense(10, activation='softmax')
    elif target == TARGET_YEAR:
        return Dense(1, activation='relu')
    raise "Unsupported Target"

def initialize_first_model(target=TARGET, input_shape=INPUT_SHAPE):

    '''
    Model architecture and compiling
    input_shape : INPUT_SHAPE_30S (30 s) ou INPUT_SHAPE_5S (5 s), INPUT_SHAPE par défaut
    '''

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
        optimizer=create_optimizer(),
        metrics=['accuracy']
    )

    return model

def create_RNN_01(*, target=TARGET,  only_safe_genres=False, input_shape=INPUT_SHAPE):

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
        last_layer(target, only_safe_genres=only_safe_genres)
        ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer=create_optimizer(learning_rate=0.001),
        metrics=['accuracy'],
    )

    return model
