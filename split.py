"""
split.py : programme 1 du sujet.
Étape 2 de la feuille de route.

Rôle : couper data/data.csv en deux fichiers, data/data_train.csv (environ 80 %)
et data/data_valid.csv (environ 20 %), après avoir mélangé les lignes.
Le split est stratifié : chaque fichier garde ~37 % de M, comme data.csv.

Utilisation (depuis la racine du projet) :
  python3 split.py              -> seed 42 par défaut
  python3 split.py --seed 7     -> autre mélange, lui aussi reproductible

À retenir :
  - une même seed redonne exactement les mêmes fichiers (le sujet l'autorise) ;
  - les deux fichiers font 569 lignes au total.
"""

import argparse
import random

parser = argparse.ArgumentParser(description="Split data.csv into a training set and a validation set.")
parser.add_argument("--seed", type=int, default=42, help="seed used to shuffle the lines (default: 42)")
args = parser.parse_args()

with open("data/data.csv") as file:
    lines = file.read().splitlines()

random.seed(args.seed)

# Split stratifié : on sépare les M et les B, puis on coupe chaque groupe à 80 %.
# Ainsi les deux fichiers gardent la même proportion de M que data.csv (~37 %).
malignant = []
benign = []
for line in lines:
    diagnosis = line.split(",")[1]   # 2e colonne : "M" ou "B"
    if diagnosis == "M":
        malignant.append(line)
    else:
        benign.append(line)

train = []
valid = []
for group in [malignant, benign]:
    random.shuffle(group)
    split_index = int(len(group) * 0.8)
    train += group[:split_index]
    valid += group[split_index:]

# Sinon les fichiers contiendraient tous les M puis tous les B.
random.shuffle(train)
random.shuffle(valid)

with open("data/data_train.csv", "w") as file:
    file.write("\n".join(train) + "\n")

with open("data/data_valid.csv", "w") as file:
    file.write("\n".join(valid) + "\n")

print(f"seed: {args.seed}")
for name, subset in [("data/data_train.csv", train), ("data/data_valid.csv", valid)]:
    n_malignant = sum(1 for line in subset if line.split(",")[1] == "M")
    print(f"{name}: {len(subset)} lines, {n_malignant} M ({n_malignant / len(subset) * 100:.1f} %)")
