from keras import Sequential, Input
from keras.layers import Conv1D,  Dense, LSTM, Flatten

from sound_time_machine.params import *
from sound_time_machine.model_creation.utils import *

def create_CNN_RNN(*,
                   target=TARGET, only_safe_genres=True, input_shape=INPUT_SHAPE,
                   learning_rate=0.001):
    # from https://medium.com/data-science/using-cnns-and-rnns-for-music-genre-recognition-2435fb2ed6af
    model = Sequential([
        Conv1D(96, kernel_size=4, activation='relu'),
        Conv1D(20, kernel_size=4, activation='relu'),
        Conv1D(20, kernel_size=4, activation='relu'),
        LSTM(96),
        Dense(64, activation='relu'),
        last_layer(target, only_safe=only_safe_genres)
    ])
    model.compile(
        loss='categorical_crossentropy',
        optimizer=create_optimizer(learning_rate=learning_rate),
        metrics=['accuracy'],
    )
    return model


def create_CNN_RNN_2(*,
                   target=TARGET, only_safe_genres=True, input_shape=INPUT_SHAPE,
                   learning_rate=0.001):
    # from https://medium.com/data-science/using-cnns-and-rnns-for-music-genre-recognition-2435fb2ed6af
    model = Sequential([
        # Input(shape=INPUT_SHAPE),
        Conv1D(96, kernel_size=32, activation='relu'),
        Conv1D(40, kernel_size=16, activation='relu'),
        Conv1D(20, kernel_size=8, activation='relu'),
        # Flatten(),
        LSTM(96),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        last_layer(target, only_safe=only_safe_genres)
    ])
    model.compile(
        loss='categorical_crossentropy',
        optimizer=create_optimizer(learning_rate=learning_rate),
        metrics=['accuracy'],
    )
    return model
