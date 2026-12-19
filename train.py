"""
train.py : programme 2 du sujet.
Étapes 7, 8 et 9 de la feuille de route (carnet, section « L'entraînement »).

Rôle :
  - lire les options en ligne de commande (couches, epochs, learning rate,
    taille de batch...) ;
  - charger data_train.csv et data_valid.csv, puis les prétraiter ;
  - entraîner le réseau et afficher loss et val_loss à chaque epoch ;
  - garder l'historique des métriques dans des listes ;
  - tracer les 2 courbes à la fin : loss et accuracy ;
  - sauvegarder le modèle : topologie, poids, et statistiques de standardisation.

Utilisation (après split.py) :
  python train.py
  python train.py --layer 24 24 24 --epochs 84 --batch_size 8 --learning_rate 0.0314
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from src.functions import accuracy, categorical_crossentropy
from src.network import Network
from src.preprocessing import compute_stats, load_csv, one_hot, standardize

MODEL_PATH = "saved_model.npy"
CURVES_PATH = "learning_curves.png"


# ---------- Options ----------

def positive_int(text):
    """Pour argparse : refuse 0, les négatifs et tout ce qui n'est pas un entier."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} must be greater than 0")
    return value


def positive_float(text):
    """Pareil, pour un nombre à virgule (le learning rate)."""
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text} must be a number greater than 0")
    return value


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the multilayer perceptron.")
    parser.add_argument("--train", default="data/data_train.csv", help="training set")
    parser.add_argument("--valid", default="data/data_valid.csv", help="validation set")
    parser.add_argument("--layer", type=positive_int, nargs="+", default=[24, 24],
                        help="size of each hidden layer (default: 24 24)")
    parser.add_argument("--activation", choices=["sigmoid", "relu"], default="sigmoid",
                        help="activation of the hidden layers (default: sigmoid)")
    parser.add_argument("--loss", choices=["categoricalCrossentropy"],
                        default="categoricalCrossentropy", help="loss function")
    parser.add_argument("--epochs", type=positive_int, default=70)
    parser.add_argument("--batch_size", type=positive_int, default=8)
    parser.add_argument("--learning_rate", type=positive_float, default=0.03)
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for the weights and the shuffles (default: 42)")
    return parser.parse_args()


# ---------- Entraînement ----------

def train_one_epoch(network, X, Y, batch_size, learning_rate):
    """Un passage complet sur le train, petit paquet par petit paquet."""
    order = np.random.permutation(len(X))    # les numéros de patients, mélangés
    for start in range(0, len(X), batch_size):
        batch = order[start:start + batch_size]
        network.forward(X[batch])            # 1. prédire
        network.backward(Y[batch])           # 2. calculer dW et db
        network.update(learning_rate)        # 3. corriger W et b


def train(network, X_train, Y_train, X_valid, Y_valid, args):
    """Répète les epochs, affiche les métriques et renvoie leur historique."""
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    width = max(2, len(str(args.epochs)))  # pour écrire 01/70, ou 001/100

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(network, X_train, Y_train, args.batch_size, args.learning_rate)

        # On mesure seulement : pas de backward ici, donc la validation
        # ne modifie jamais les poids.
        P_train = network.forward(X_train)
        P_valid = network.forward(X_valid)
        history["loss"].append(categorical_crossentropy(Y_train, P_train))
        history["val_loss"].append(categorical_crossentropy(Y_valid, P_valid))
        history["accuracy"].append(accuracy(Y_train, P_train))
        history["val_accuracy"].append(accuracy(Y_valid, P_valid))

        print(f"epoch {epoch:0{width}d}/{args.epochs}"
              f" - loss: {history['loss'][-1]:.4f}"
              f" - val_loss: {history['val_loss'][-1]:.4f}")
    return history


# ---------- Sauvegarde ----------

def save_model(path, network, activation, mean, std):
    """Écrit tout ce dont predict.py aura besoin pour refaire les mêmes calculs."""
    model = {
        "sizes": network.sizes,
        "activation": activation,
        "W": [layer.W for layer in network.layers],
        "b": [layer.b for layer in network.layers],
        "mean": mean,
        "std": std,
    }
    np.save(path, model, allow_pickle=True)


# ---------- Courbes ----------

def plot_curves(history, path):
    """Deux graphiques côte à côte : loss et accuracy, train et validation."""
    epochs = range(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, name, title in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        axis.plot(epochs, history[name], label=f"training {name}")
        axis.plot(epochs, history["val_" + name], "--", label=f"validation {name}")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.set_ylabel(name)
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.show()


# ---------- Programme ----------

def main():
    args = parse_arguments()

    try:
        X_train, y_train = load_csv(args.train)
        X_valid, y_valid = load_csv(args.valid)
    except OSError as error:
        raise SystemExit(f"Error: {error} (did you run split.py first?)")

    mean, std = compute_stats(X_train)       # sur le train uniquement
    X_train = standardize(X_train, mean, std)
    X_valid = standardize(X_valid, mean, std)
    Y_train = one_hot(y_train)
    Y_valid = one_hot(y_valid)
    print(f"x_train shape : {X_train.shape}")
    print(f"x_valid shape : {X_valid.shape}")

    # 30 entrées, les couches cachées choisies, 2 sorties (B et M)
    sizes = [X_train.shape[1], *args.layer, 2]
    network = Network(sizes, args.activation, args.seed)
    history = train(network, X_train, Y_train, X_valid, Y_valid, args)
    print(f"accuracy: {history['accuracy'][-1]:.4f}"
          f" - val_accuracy: {history['val_accuracy'][-1]:.4f}")

    print(f"> saving model './{MODEL_PATH}' to disk...")
    save_model(MODEL_PATH, network, args.activation, mean, std)
    plot_curves(history, CURVES_PATH)


if __name__ == "__main__":
    main()
