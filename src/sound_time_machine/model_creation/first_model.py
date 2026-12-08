from keras import Sequential, Input, layers
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense, LSTM

from sound_time_machine.params import *
from sound_time_machine.model_creation.utils import *


def initialize_first_model(target: str = TARGET, input_shape=INPUT_SHAPE):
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
