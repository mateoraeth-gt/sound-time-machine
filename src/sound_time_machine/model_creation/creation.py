from keras import Sequential, Input, layers
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, LSTM, Dropout

from sound_time_machine.params import *

# Baseline model

INPUT_SHAPE = (128, 1292, 1)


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

def initialize_first_model(target=TARGET):

    '''
    Model architecture and compiling
    '''

    model = Sequential([
        Input(shape=INPUT_SHAPE),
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

def create_RNN_01(target=TARGET):

    # Architecture from https://towardsdatascience.com/recurrent-neural-nets-for-audio-classification-81cb62327990/
    model = Sequential([
        LSTM(128,input_shape=INPUT_SHAPE[:-1]),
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
