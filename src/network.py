"""
network.py : les couches et le réseau.
Étapes 4 et 6 de la feuille de route (carnet, sections « Le réseau »
et « Rétropropagation »).

Contenu :
  - DenseLayer : une couche dense, avec ses poids W, son biais b et
    sa méthode forward (étape 4). Le backward viendra à l'étape 6.
  - Network : un réseau construit à partir d'une liste de tailles,
    par exemple [30, 24, 24, 2], qui enchaîne les couches.

Formes (n = nombre de patients) :
  X  : (n, 30)          entrée
  W  : (entrees, sorties)
  b  : (1, sorties)
  Z  : (n, sorties)     Z = X @ W + b
  A  : (n, sorties)     A = activation(Z)
"""

import numpy as np

from src.functions import (sigmoid, relu, softmax,
                           sigmoid_derivative, relu_derivative)

ACTIVATIONS = {
    "sigmoid": sigmoid,
    "relu": relu,
    "softmax": softmax,
}


def he_uniform(n_inputs, n_outputs):
    """Poids de départ tirés au hasard entre -limite et +limite,
    avec limite = sqrt(6 / n_inputs)."""
    limit = np.sqrt(6 / n_inputs)
    return np.random.uniform(-limit, limit, (n_inputs, n_outputs))


class DenseLayer:
    """Une couche où chaque neurone est relié à toutes les entrées."""

    def __init__(self, n_inputs, n_outputs, activation):
        self.W = he_uniform(n_inputs, n_outputs)
        self.b = np.zeros((1, n_outputs))
        self.activation_name = activation
        self.activation = ACTIVATIONS[activation]

    def forward(self, X):
        """Fait passer les patients X dans la couche et renvoie A.
        Garde X, Z et A en mémoire : le backward en aura besoin."""
        self.X = X
        self.Z = X @ self.W + self.b
        self.A = self.activation(self.Z)
        return self.A

    def activation_derivative(self):
        """La pente de l'activation, pour chaque patient et chaque neurone."""
        if self.activation_name == "sigmoid":
            return sigmoid_derivative(self.A)
        if self.activation_name == "relu":
            return relu_derivative(self.Z)

    def backward(self, dA):
        """Reçoit dA, le message d'erreur venu de la couche d'après.
        Calcule dW et db (de combien corriger W et b),
        et renvoie le message pour la couche d'avant."""
        if self.activation_name == "softmax":
            dZ = dA                                 # déjà (P - Y) / n
        else:
            dZ = dA * self.activation_derivative()  # message × pente
        self.dW = self.X.T @ dZ                     # message × entrée
        self.db = dZ.sum(axis=0, keepdims=True)     # message × 1
        return dZ @ self.W.T                        # message × poids


class Network:
    """Un réseau : une liste de couches qu'on traverse dans l'ordre."""

    def __init__(self, sizes, hidden_activation="sigmoid", seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.sizes = sizes
        self.layers = []
        for i in range(len(sizes) - 1):
            is_last = (i == len(sizes) - 2)
            activation = "softmax" if is_last else hidden_activation
            self.layers.append(DenseLayer(sizes[i], sizes[i + 1], activation))

    def forward(self, X):
        """Fait traverser tout le réseau et renvoie P (n, 2)."""
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, Y):
        """Rétropropagation : à appeler juste après forward.
        Part de l'erreur en sortie et remonte les couches à l'envers."""
        P = self.layers[-1].A
        message = (P - Y) / len(Y)
        for layer in reversed(self.layers):
            message = layer.backward(message)

    def update(self, learning_rate):
        """Descente de gradient : un petit pas contre la pente."""
        for layer in self.layers:
            layer.W -= learning_rate * layer.dW
            layer.b -= learning_rate * layer.db
