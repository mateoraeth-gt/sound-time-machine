from keras import Sequential, Input
from keras.layers import Conv2D, MaxPool2D, BatchNormalization, GlobalAveragePooling2D, Dense, Dropout

from sound_time_machine.params import *
from sound_time_machine.model_creation.utils import *


def model_CNN_V2(target: str = TARGET_GENRE, *, only_safe: bool = False, input_shape=INPUT_SHAPE_5S):

    model = Sequential([
        Input(shape=input_shape),

        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2)),

        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPool2D((2, 2)),

        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        last_layer(target, only_safe=only_safe),
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer=create_optimizer(learning_rate=0.001),   
        metrics=['accuracy']
    )

    return model
