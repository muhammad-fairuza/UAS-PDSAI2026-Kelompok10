"""Mesin model untuk demo: Random Forest (Paper A) dan SMOTE-ENN + Random Forest (Paper B).

Preprocessing dan hiperparameter sama dengan notebook UAS:
winsorization persentil 90, MinMaxScaler, RandomForestClassifier default (random_state=42),
SMOTE (k=5) lalu ENN (k=3, kind_sel='all') hanya pada data latih.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

FEATURES = ['serum_creatinine', 'ejection_fraction', 'sex']
TARGET = 'DEATH_EVENT'
WINSOR_COLS = ['creatinine_phosphokinase', 'ejection_fraction', 'platelets', 'serum_creatinine', 'serum_sodium']
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'heart_failure_clinical_records_dataset.csv')


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    limits = {c: df[c].quantile(0.90) for c in WINSOR_COLS}
    for c, upper in limits.items():
        df[c] = df[c].clip(upper=upper)
    return df, limits


def smote(X, y, k=5, random_state=42):
    rng = np.random.default_rng(random_state)
    cls, cnt = np.unique(y, return_counts=True)
    minority, n_new = cls[np.argmin(cnt)], cnt.max() - cnt.min()
    Xm = X[y == minority]
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Xm).kneighbors(Xm, return_distance=False)[:, 1:]
    base = rng.integers(0, len(Xm), n_new)
    neigh = idx[base, rng.integers(0, k, n_new)]
    X_new = Xm[base] + rng.random((n_new, 1)) * (Xm[neigh] - Xm[base])
    return np.vstack([X, X_new]), np.concatenate([y, np.full(n_new, minority)])


def enn(X, y, k=3):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    keep = (y[idx] == y[:, None]).all(axis=1)
    return X[keep], y[keep]


class HeartFailureModel:
    """sampler='none' -> Metode A (Paper A); sampler='smoteenn' -> Metode B (Paper B)."""

    def __init__(self, sampler='none', random_state=42):
        self.sampler, self.random_state = sampler, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.scaler = MinMaxScaler().fit(X)
        Xs = self.scaler.transform(X)
        if self.sampler == 'smoteenn':
            Xs, y = smote(Xs, y, random_state=self.random_state)
            Xs, y = enn(Xs, y)
        self.n_train = np.bincount(y)
        self.rf = RandomForestClassifier(random_state=self.random_state).fit(Xs, y)
        return self

    def predict_proba(self, X):
        return self.rf.predict_proba(self.scaler.transform(np.asarray(X, float)))[:, 1]


def train_models(df):
    X, y = df[FEATURES].values, df[TARGET].values
    return {'A': HeartFailureModel('none').fit(X, y), 'B': HeartFailureModel('smoteenn').fit(X, y)}


if __name__ == '__main__':
    data, lim = load_data()
    models = train_models(data)
    sample = [[1.9, 20, 1]]  # serum creatinine, ejection fraction, sex (1 = laki-laki)
    for name, m in models.items():
        print(name, 'probabilitas meninggal =', round(float(m.predict_proba(sample)[0]), 3), '| data latih', m.n_train.tolist())
