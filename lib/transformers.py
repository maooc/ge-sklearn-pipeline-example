import numpy as np
import pandas as pd


def ftransformer_cut(X, **kwargs):
    # Convert to numpy array if DataFrame is passed
    if isinstance(X, pd.DataFrame):
        X = X.values
    assert isinstance(X, np.ndarray)
    if 'labels' not in kwargs:
        kwargs['labels'] = False
    assert kwargs['labels'] == False
    for jj in range(X.shape[1]):
        X[:, jj] = pd.cut(x=X[:, jj], **kwargs)
    return X
