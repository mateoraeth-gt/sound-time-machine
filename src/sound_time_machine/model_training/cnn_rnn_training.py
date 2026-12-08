from sound_time_machine.data_load.filter import filter_safe_genres, generate_balanced_train_test
from sound_time_machine.model_training.model import model_fit
from sound_time_machine.model_creation.cnn_rnn import create_CNN_RNN_2
from sound_time_machine.data_load.local import spec_on_disk, spec_target_from
from sound_time_machine.data_preprocessing.preprocessing import sample_target
from sound_time_machine.params import *
import joblib
import json
from keras.callbacks import ModelCheckpoint

def check(model_name:str):
    checkpoint_filepath = f'../model/genre/{model_name}checkpoint.model.keras'
    return ModelCheckpoint(
        filepath=checkpoint_filepath,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True)

def train(epochs=200):
    safe_ids = filter_safe_genres(spec_on_disk(on_5s=True))

    test = 1
    nb_test = 1
    batch_size=8
    learning_rate=0.004
    patience = 50

    model_name = f'cnn-rnn-2-test-{test}-batch-{batch_size}-safe-balanced-{nb_test}-test-{learning_rate}-lr-{patience}-patience'

    train_ids, test_ids = generate_balanced_train_test(safe_ids, nb_test=nb_test)
    with open(f'../model/genre/{model_name}-train-tests.test', 'w') as f:
        json.dump({'test':test_ids, 'train':train_ids}, f)

    model = create_CNN_RNN_2(only_safe_genres=True, input_shape=INPUT_SHAPE_5S, learning_rate=learning_rate)
    X_train, y_train = spec_target_from(train_ids, on_5s=True, filter_safe_genre=True)
    history = model_fit(
        model, X_train, y_train,
        epochs=epochs, batch_size=batch_size, patience=patience,
        callbacks=[check(model_name)])
    return history
