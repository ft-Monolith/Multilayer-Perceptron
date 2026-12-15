"""
preprocessing.py : préparer les données pour le réseau.
Étape 3 de la feuille de route (carnet, section « Les données »).

Ce fichier ne se lance pas tout seul : train.py et predict.py
importeront ses fonctions.

Utilisation prévue dans train.py :
    X_train, y_train = load_csv("data/data_train.csv")
    X_valid, y_valid = load_csv("data/data_valid.csv")

    mean, std = compute_stats(X_train)            # sur le TRAIN uniquement
    X_train = standardize(X_train, mean, std)
    X_valid = standardize(X_valid, mean, std)     # mêmes mean et std

    Y_train = one_hot(y_train)
    Y_valid = one_hot(y_valid)

mean et std seront sauvegardés avec le modèle : predict.py en aura besoin.
"""

import numpy as np


def load_csv(path):
    """Lit un CSV du dataset et renvoie X (n, 30) et y (n,) avec M = 1, B = 0."""
    data = np.genfromtxt(path, delimiter=",", dtype=str)
    # colonne 0 : identifiant, ignorée car elle ne dit rien sur la tumeur
    # colonne 1 : diagnostic "M" ou "B"
    # colonnes 2 à 31 : les 30 mesures
    X = data[:, 2:].astype(float)
    y = (data[:, 1] == "M").astype(int)   # True/False devient 1/0
    return X, y


def one_hot(y):
    """Transforme y (n,) en matrice (n, 2) : B (0) -> [1, 0], M (1) -> [0, 1]."""
    Y = np.zeros((len(y), 2))
    # pour chaque ligne i, on met un 1 dans la colonne y[i]
    Y[np.arange(len(y)), y] = 1
    return Y


def compute_stats(X):
    """Moyenne et écart-type de chaque colonne. À appeler sur le TRAIN seulement."""
    mean = X.mean(axis=0)   # forme (30,)
    std = X.std(axis=0)     # forme (30,)
    return mean, std


def standardize(X, mean, std):
    """Met chaque feature à l'échelle (x - moyenne) / écart-type, avec les stats du train."""
    return (X - mean) / std
