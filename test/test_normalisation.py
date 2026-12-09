import os
import numpy as np
from src.training.pipeline import calcul_stats, EspaceLatent, LATENT_KEY, TARGET_KEY

"""Test normalisation and denormalisation.

Create 2 small files with known values, check the min and max given by
calcul_stats, check that train and eval use the same stats, check some
normalised values, then check that denormalisation gives back y.

Implemented by: Donia Alfonsi
"""
n = 1000
x_train = np.zeros((n, 2))
x_train[:, 0] = np.linspace(0, 10, n)
x_train[:, 1] = np.linspace(-5, 5, n)
y_train = np.linspace(0.5, 4.5, n)

m = 300
x_eval = np.zeros((m, 2))
x_eval[:, 0] = np.linspace(2, 12, m)
x_eval[:, 1] = np.linspace(-8, 3, m)
y_eval = np.linspace(1, 3, m)

np.save("test_train.npy", {LATENT_KEY: x_train, TARGET_KEY: y_train})
np.save("test_eval.npy", {LATENT_KEY: x_eval, TARGET_KEY: y_eval})

# Normalisation
stats = calcul_stats("test_train.npy", "test_eval.npy")
print("1. x_min :", stats["x_min"], "  attendu : [0, -8]")
print("   x_max :", stats["x_max"], "  attendu : [12, 5]")
print("   y_min :", stats["y_min"], "  attendu : 0.5")
print("   y_max :", stats["y_max"], "  attendu : 4.5")

train = EspaceLatent("test_train.npy", **stats)
evaluation = EspaceLatent("test_eval.npy", **stats)
print("2. y_min train / eval :", float(train.y_min), float(evaluation.y_min), "  attendu : 2 fois 0.5")
print("   y_range train / eval :", float(train.y_range), float(evaluation.y_range), "  attendu : 2 fois 4")

x, z_debut = evaluation[0]
x, z_fin = evaluation[m - 1]
print("3. z eval premier / dernier :", float(z_debut), float(z_fin), "  attendu : -0.75, 0.25")

x_debut, z = evaluation[0]
x_fin, z = evaluation[m - 1]
print("4. x2 eval premier / x1 eval dernier :", float(x_debut[1]), float(x_fin[0]), "  attendu : -1, 1")

# Dénormalisation
ecart_max = 0
for i in range(len(train)):
    x, z_norm = train[i]
    z_retrouve = (z_norm + 1) / 2 * train.y_range + train.y_min
    ecart = abs(float(z_retrouve) - y_train[i])
    if ecart > ecart_max:
        ecart_max = ecart
print("5. ecart max train :", ecart_max, "  attendu : environ 0")

ecart_max = 0
for i in range(len(evaluation)):
    x, z_norm = evaluation[i]
    z_retrouve = (z_norm + 1) / 2 * evaluation.y_range + evaluation.y_min
    ecart = abs(float(z_retrouve) - y_eval[i])
    if ecart > ecart_max:
        ecart_max = ecart
print("   ecart max eval :", ecart_max, "  attendu : environ 0")

os.remove("test_train.npy")
os.remove("test_eval.npy")