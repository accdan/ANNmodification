import csv
import numpy as np

def load_csv(file_path, return_type="numpy", delimiter=","):
    with open(file_path, "r") as f:
        reader = list(csv.reader(f, delimiter=delimiter))
    data = reader[1:]  # skip header

    if return_type == "list":
        return data

    # default numpy
    return np.array(data, dtype=float)

def split_features_target(data):
    return data[:, :-1], data[:, -1]