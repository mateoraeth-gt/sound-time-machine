import random
from sklearn.model_selection import test_train_split


BASIC = "basic"
NO_ARTIST_LEAK = "no_artist_leak"

class TrainTestSplit:

    def __init__(self, *, strategy=BASIC, test_size=0.3):
        self.strategy = strategy
        self.test_size = test_size

    def split_X_y(self, X, y):
        '''split done on target and feature'''
        if self.strategy==BASIC:
            return test_train_split(X, y, test_size=self.test_size)

    def split_ids(self, ids):
        ''' Split on a list of ids'''
        test_size = int(len(ids)*self.test_size)
        if self.strategy==BASIC:
           test_ids = random.sample(ids, test_size)
           train_ids = [id for id in ids if id not in test_ids]
           return train_ids, test_ids
