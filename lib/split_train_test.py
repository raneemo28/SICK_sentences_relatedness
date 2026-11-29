"""Split SICK into train/test masks."""


def split_train_test(df):
    """Boolean masks (train, test); TRAIN + TRIAL are used for training."""
    train = (df.SemEval_set != "TEST").values
    return train, ~train
