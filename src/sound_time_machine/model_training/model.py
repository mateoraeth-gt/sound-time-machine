# Data
import matplotlib.pyplot as plt

# Deep Learning

import numpy as np
from keras.callbacks import EarlyStopping


# Meta evaluation functions

def meta_eval_train(model, X_train, y_train, *, plot_loss=False, show_accuracy=False):
    history = model_fit(model, X_train, y_train)
    if plot_loss:
        plot_train_loss(history)
    if show_accuracy:
        plot_accuracy(history)



def model_fit(model, X, y, *, epochs: int = 1, batch_size: int = 1, patience: int = 5, callbacks=[]):

    es = EarlyStopping(patience=5, restore_best_weights=True)
    callbacks.append(es)

    return model.fit(
        x=X,
        y=y,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks,
        validation_split=0.2,
        shuffle=True
        )


def model_accuracy(model, X, y):
    return f'Accuracy: {model.evaluate(X, y)[1]}'



def plot_train_loss(history):

    plt.plot(history.history['loss'])
    plt.title('Train loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.show()


def plot_accuracy(history):

    plt.plot(history.history['accuracy'])
    plt.title('Train Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.show()
