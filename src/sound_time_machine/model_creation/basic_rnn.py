from keras import Sequential, Input
from keras.layers import Dense, LSTM, Dropout


from sound_time_machine.params import *
from sound_time_machine.model_creation.utils import *


def create_RNN_01(*, target: str = TARGET,  only_safe=False, input_shape=INPUT_SHAPE):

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
        last_layer(target, only_safe=only_safe)
        ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer=create_optimizer(learning_rate=0.001),
        metrics=['accuracy'],
    )
    return model
