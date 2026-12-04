from keras import Sequential, Input, layers

from sound_time_machine.params import *

# Baseline model

def initialize_first_model(target=TARGET):

    '''
    Model architecture and compiling
    '''

    last_layer = None
    if target == TARGET_GENRE:
        last_layer = layers.Dense(12, activation='softmax')
    elif target == TARGET_DECADE:
        last_layer = layers.Dense(10, activation='softmax')
    elif target == TARGET_YEAR:
        last_layer = layers.Dense(1, activation='relu')
    else:
        raise "Unsupported Target"

    model = Sequential([
        Input(shape=(128, 1292, 1)),
        layers.Conv2D(8, (4,4), activation='relu', padding='same'),
        layers.MaxPool2D(pool_size=(2,2)),
        layers.Conv2D(16, (3,3), activation='relu'),
        layers.MaxPool2D(pool_size=(2,2)),
        layers.Flatten(),
        layers.Dense(10, activation='relu'),
        last_layer
    ]
    )

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model
