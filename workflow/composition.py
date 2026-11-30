"""Identity and metric functions from the Paper 01 audit."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CHEMISTRY = ["C", "Si", "Mn", "Cr", "Mo", "Ni", "Al", "Cu", "ppmB"]


def normalize(labels):
    return labels.str.strip().str.upper()


def groups_for_composition(labels, profiles):
    """Join IDs transitively whenever an archived chemistry profile is shared."""
    parent = dict(zip(labels, labels))
    first = {}

    def root(label):
        while parent[label] != label:
            label = parent[label]
        return label

    for label, profile in zip(labels, profiles):
        parent[root(label)] = root(first.setdefault(profile, label))
    return np.array([root(label) for label in labels])


def metrics(y, pred):
    return dict(R2=r2_score(y, pred), RMSE=np.sqrt(mean_squared_error(y, pred)),
                MAE=mean_absolute_error(y, pred))
