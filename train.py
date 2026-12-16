"""Step 2: train the gesture classifier."""
import csv

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hand import DATA, MODEL

if not DATA.exists():
    raise SystemExit("No data yet. Run collect.py first.")
with DATA.open() as f:
    rows = list(csv.reader(f))
y = np.array([r[0] for r in rows])
X = np.array([r[1:] for r in rows], dtype=float)
if len(set(y)) < 2:
    raise SystemExit("Record at least two different gestures.")

# Hold out the LAST 20% of each gesture. A random split would put nearly
# identical neighbouring frames in both sets and inflate the score.
test = np.zeros(len(y), dtype=bool)
for name in set(y):
    idx = np.flatnonzero(y == name)
    test[idx[int(len(idx) * 0.8):]] = True


def new_model():
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=600, random_state=1))


model = new_model().fit(X[~test], y[~test])
print(classification_report(y[test], model.predict(X[test])))

joblib.dump(new_model().fit(X, y), MODEL)
print(f"Saved {MODEL.name}")
