from keras.layers import Dense
from keras.optimizers import Adam

from sound_time_machine.data_preprocessing.target import get_categories

from sound_time_machine.params import TARGET, TARGET_GENRE, TARGET_DECADE, TARGET_YEAR

def create_optimizer(*, learning_rate=0.01):
    return Adam(learning_rate=learning_rate)


def last_layer(target: str = TARGET, *, only_safe: bool = False):
    """Last Layer is e Dense layer with correct final dimension
    It depends on the target and also on if we use safe target or not."""

    target_categories = get_categories(target=target, filter_safe=only_safe)

    if target in [TARGET_GENRE, TARGET_DECADE]:
       return Dense(len(target_categories), activation='softmax')

    elif target == TARGET_YEAR:
        return Dense(1, activation='relu')

    raise "Unsupported Target"
