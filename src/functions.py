"""
functions.py : les fonctions mathématiques du réseau.
Étapes 4 et 5 de la feuille de route (carnet, sections « Le neurone »
et « Softmax et erreur »).

Contenu :
  - les activations : sigmoid, relu, softmax ;
  - les dérivées de sigmoid et relu (pour la rétropropagation, étape 6) ;
  - les fonctions d'erreur : categorical cross-entropy, binary cross-entropy ;
  - l'accuracy (taux de bonnes prédictions).

Conventions  :
  - Z : sortie de la somme pondérée d'une couche, forme (n, nb_neurones)
  - A : sortie de l'activation, même forme que Z
  - Y : vérité en one-hot, forme (n, 2), colonne 0 = B, colonne 1 = M
  - P : probabilités données par softmax, forme (n, 2), mêmes colonnes que Y
"""

import numpy as np

# Pour ne jamais calculer log(0), qui vaut -infini.
EPSILON = 1e-15


# ---------- Activations ----------

def sigmoid(z):
    """Ramène chaque valeur entre 0 et 1 : 1 / (1 + e^(-z))."""
    z = np.clip(z, -500, 500)   # évite que np.exp déborde pour des z énormes
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    """Dérivée de sigmoid, calculée à partir de sa SORTIE a = sigmoid(z)."""
    return a * (1 - a)


def relu(z):
    """Garde les valeurs positives, remplace les négatives par 0."""
    return np.maximum(0, z)


def relu_derivative(z):
    """1 là où z > 0, 0 ailleurs. Calculée à partir de z (l'ENTRÉE de relu)."""
    return (z > 0).astype(float)


def softmax(z):
    """Transforme chaque ligne de scores en probabilités qui font 1 au total."""
    # On retire le max de chaque ligne : le résultat ne change pas,
    # mais np.exp ne reçoit jamais de grands nombres, donc ne déborde pas.
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


# ---------- Fonctions d'erreur ----------

def categorical_crossentropy(Y, P):
    """Perte d'entraînement : moyenne de -log(probabilité donnée à la bonne classe)."""
    P = np.clip(P, EPSILON, 1 - EPSILON)
    # Y * log(P) ne garde que la case de la bonne classe (les autres sont à 0)
    return -np.mean(np.sum(Y * np.log(P), axis=1))


def binary_crossentropy(y, p):
    """Erreur demandée par le sujet pour predict.py.

    y : vérité en 0/1, forme (n,)    (1 = M)
    p : probabilité d'être M, forme (n,), c'est-à-dire P[:, 1]
    """
    p = np.clip(p, EPSILON, 1 - EPSILON)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------- Métrique ----------

def accuracy(Y, P):
    """Proportion de patients pour qui la classe la plus probable est la bonne."""
    predictions = np.argmax(P, axis=1)   # 0 (B) ou 1 (M) pour chaque patient
    verite = np.argmax(Y, axis=1)
    return np.mean(predictions == verite)
