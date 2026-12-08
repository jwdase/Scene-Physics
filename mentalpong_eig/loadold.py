import pickle, pandas as pd
class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == 'pandas.core.indexes.numeric':
            return pd.Index
        return super().find_class(mod, name)
def load(fn):
    with open(fn, 'rb') as f: return _U(f).load()
