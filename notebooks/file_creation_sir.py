# creation des fichiers avec les variables SIR (pour le tester avec le réseau)
# les choix (doublons, H=40, nombre de variables) sont expliques dans le notebook Notebook_TW121MI.ipynb

import numpy as np

H = 40
liste_d = [3, 8, 28]


def charger(chemin):
    donnees = np.load(chemin, allow_pickle=True).item()
    x = np.array(donnees["final_latent"], dtype=np.float64)
    y = np.array(donnees["z_true"], dtype=np.float64).ravel()
    return x, y


def faire_tranches(y, H):
    tranches = []
    for i in range(H):
        bas = np.quantile(y, i / H)
        haut = np.quantile(y, (i + 1) / H)
        if i == H - 1:
            masque = (y >= bas) & (y <= haut)
        else:
            masque = (y >= bas) & (y < haut)
        tranches.append(np.where(masque)[0])
    return tranches


def calcul_M(z, tranches):
    n = len(z)
    M = np.zeros((z.shape[1], z.shape[1]))
    for t in tranches:
        if len(t) > 0:
            m = z[t].mean(axis=0).reshape(-1, 1)
            M = M + len(t) / n * (m @ m.T)
    return M


x_train, y_train = charger("data/epoch_40_train_results.npy")
x_eval, y_eval = charger("data/epoch_40_val_results.npy")

# Doublons
vu = {}
a_supprimer = []
for i in range(len(x_train)):
    ligne = tuple(x_train[i])
    if ligne in vu:
        a_supprimer.append(i)
    else:
        vu[ligne] = i
x_train = np.delete(x_train, a_supprimer, axis=0)
y_train = np.delete(y_train, a_supprimer)
print("doublons enleves :", len(a_supprimer))

# Blanchiment
moyenne_train = x_train.mean(axis=0)
x_train_c = x_train - moyenne_train
x_eval_c = x_eval - moyenne_train

valeurs, vecteurs = np.linalg.eigh(np.cov(x_train_c, rowvar=False))
valeurs = np.maximum(valeurs, 1e-8 * valeurs.max())
sigma_inv_half = vecteurs @ np.diag(1 / np.sqrt(valeurs)) @ vecteurs.T
z_train = x_train_c @ sigma_inv_half

# Directions de la sir
tranches = faire_tranches(y_train, H)
vp, eta = np.linalg.eigh(calcul_M(z_train, tranches))
eta = eta[:, ::-1]

for d in liste_d:
    recette = sigma_inv_half @ eta[:, :d]
    sir_train = x_train_c @ recette
    sir_eval = x_eval_c @ recette

    np.save("data/sir_train_" + str(d) + ".npy", {"z_true": y_train, "final_latent": sir_train})
    np.save("data/sir_eval_" + str(d) + ".npy", {"z_true": y_eval, "final_latent": sir_eval})

    # la recette (réfléxion pour intégré au réseau)
    #s_min = sir_train.min(axis=0)
    #s_range = sir_train.max(axis=0) - s_min
    #np.savez("data/sir_d" + str(d) + ".npz", moyenne=moyenne_train, recette=recette, s_min=s_min, s_range=s_range)
