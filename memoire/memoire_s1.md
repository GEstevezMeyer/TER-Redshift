# Estimer le redshift à l'aide des réseaux intervallistes

TER - Groupe 5
Donia ALFONSI, Gabriel ESTÉVEZ MEYER, Anthony MIRANDA
Encadrant(s) :
Master 1 MIASHS - 2026-2027

---

## Résumé

(Antho) à faire à la fin

## Abstract

(Antho, Gab, Donia) résumé en anglais

---

## Table des matières

1. Introduction
2. Contexte
3. Fondements mathématiques du réseau de Choquet
4. Fonctions de perte
5. Métriques d'évaluation
6. Données
7. Méthodologie
8. Résultats
9. Discussion et limites
10. Conclusion et perspectives

---

## 1. Introduction

(Antho)
contexte, problématique, objectifs, planz

## 2. Contexte

### 2.1 Le redshift : photométrie contre spectroscopie

En astrophysique, le décalage vers le rouge, aussi appelé redshift est un phénomène qui vient de l'expansion de l'Univers. Quand la lumière d'une galaxie lointaine voyage jusqu'à nous, l'espace qu'elle traverse s'étire, et sa longueur d'onde s'allonge progressivement avec lui. Les raies du spectre de la galaxie se retrouvent alors "décalées vers le rouge", d'où le nom. On note ce décalage z. Le redshift est directement lié à la distance de la galaxie à notre planete : plus z est grand, plus la galaxie est loin. Cette mesure de distance est utilisée dans beaucoup de domaines, de l'étude de la formation et de l'évolution des galaxies jusqu'à la cosmologie de précision (Salvato et al., 2019 ; Newman & Gruen, 2022).

Le décalage z est défini à partir de la longueur d'onde émise par la galaxie et de celle qu'on observe : z = (λ_observée − λ_émise) / λ_émise (Hogg, 1999). On peut alors écrire : λ_observée = (1 + z) × λ_émise. Le facteur (1 + z) est alors un facteur d'étirement de la lumière. Plus il est grand, plus la galaxie observée est loin.

La méthode classique pour mesurer ce z est la spectroscopie. Cette méthode consiste à décomposer la lumière de la galaxie en un spectre détaillé, et on regarde où se trouvent les raies. Plus elles sont vers le rouges plus les galaxies étudiers sont loins. Cette méthode est très précise, mais aussi très coûteuse et demande beaucoup de temps, ce qui rend compliquer son utilisation pour les centaines de millions de galaxies.

C'est pour cette raison qu'on souhaite utiliser le redshift photométrique, ou photo-z. Au lieu d'avoir d'un spectre complet, on prend simplement des images du ciel à travers quelques filtres de couleur, ce qui permet d'observer un très grand nombre de galaxies en même temps. Cependant, le redshift obtenu est moins précis que celui obtenu avec un spectre car les images contiennent moins d'informations. L'objectif est donc de trouver des méthodes qui estiment z le mieux possible à partir des images.

### 2.2 Le deep learning pour estimer le redshift

(Donia)
CNN sur les images, article de Treyer et al. 2025, limite : une seule valeur prédite

### 2.3 Les réseaux intervallistes

(Donia)
prédire une borne basse et une borne haute au lieu d'une valeur -> on a l'incertitude

## 3. Fondements mathématiques du réseau de Choquet

### 3.1 Capacités et intégrale de Choquet

(Gab)
définitions + petit exemple

### 3.2 L'opérateur MacSum

(Gab)
x+ et x-, gamma et beta, convexité

### 3.3 Architecture du réseau

(Gab)
couches MacSum, couches linéaires, activations, MinMax pour l'ordre des bornes, faire un schéma

## 4. Fonctions de perte

### 4.1 Pourquoi pas une simple RMSE

(Antho)
on a 2 sorties (les bornes), qu'est ce qu'on veut d'une perte pour un intervalle

### 4.2 RMSE sur les bornes et ses limites

(Antho)
formule, problème : intervalles trop étroits (ir très faible)

### 4.3 Le terme sur le centre de l'intervalle

(Antho)
formule, à quoi il sert, center_weight

## 5. Métriques d'évaluation

Pour savoir si notre réseau prédit bien, on utilise plusieurs métriques. Notre réseau donne un intervalle pour chaque galaxie, avec une borne basse et une borne haute, donc on doit vérifier deux choses : si la prédiction est proche du vrai redshift, et si l'intervalle est de bonne qualité.
Avant de calculer nos métriques, nous dénormalisons les prédictions et les vrais redshifts, pour les remettre à leurs valeurs d'origine. En effet, pendant l'entraînement, le redshift est ramené entre −1 et 1. Les métriques calculées sur ces valeurs transformées n'auraient pas de sens.

### 5.1 Mesure de la précision

Pour mesurer la précision, plusieurs métriques ont été mises en place : σ_MAD, biais, outliers, MAE et RMSE. Pour cela, on prend comme prédiction le centre de l'intervalle, c'est-à-dire la moyenne de la borne basse et de la borne haute et on calcule pour chaque galaxie l'erreur normalisée :

Δz = (z_prédit − z_vrai) / (1 + z_vrai)

On divise par (1 + z_vrai), le facteur d'étirement de la lumière vu en partie 2.1. En effet, les filtres ont une précision relative fixe et comme la lumière des galaxies lointaines est plus étirée, l'erreur sur leur redshift grandit avec (1 + z). Diviser l'erreur de prédiction par (1 + z) enlève alors cette dépendance et permet de comparer toutes les galaxies sur la même échelle (Wolf et al., 2004).
C'est à partir de ces erreurs normalisées Δz que le σ_MAD, le biais et les outliers sont calculés.

La métrique principale est le σ_MAD :

σ_MAD = 1,4826 × médiane( | Δz − médiane(Δz) | )

Elle mesure la dispersion des erreurs. On utilise des médianes plutôt que des moyennes, car la médiane est peu sensible aux valeurs extrêmes. Le facteur 1,4826 sert à ce que, si les erreurs suivent une loi normale, le σ_MAD soit égal à son écart-type. Ainsi, plus le σ_MAD est petit, plus les prédictions sont précises (Treyer et al., 2025).

Le biais :

b = Med( ∆z )

Le biais est donc la médiane des erreurs normalisées. Il indique si le réseau a tendance à surestimer (biais positif) ou à sous-estimer (biais négatif) le redshift.

Les outliers :

η = proportion des galaxies avec |Δz| > 0,15

η est donc la part des prédictions complètement fausses (Treyer et al., 2025). On regarde cette proportion, car le σ_MAD ne les voit presque pas.

Enfin, on calcule aussi la MAE (l'erreur absolue moyenne) et la RMSE (la racine de l'erreur quadratique moyenne) entre la prédiction et le vrai redshift, directement, sans diviser par (1 + z). Comme pour le σ_MAD, ces deux erreurs doivent être les plus petites possible. La RMSE donne plus de poids aux grosses erreurs, car elles sont mises au carré. Si la RMSE est beaucoup plus grande que la MAE, cela veut dire que quelques galaxies ont des erreurs importantes.


### 5.2 Qualité des intervalles

Pour la prédiction, il nous faut aussi que l'intervalle soit utile. On regarde donc trois choses sur cet intervalle : sa largeur, s'il contient le vrai redshift, et le score de Winkler (score combinant les deux autres informations).

Le taux d'inclusion :

ir = proportion des galaxies avec borne basse ≤ z_vrai ≤ borne haute

Le taux d'inclusion est donc la part des galaxies dont le vrai redshift se trouve dans l'intervalle prédit. S'il est trop faible, c'est que les intervalles sont trop étroits et ratent souvent le vrai redshift. Cependant, un intervalle trop large contiendrait presque toujours le vrai redshift, sans rien apprendre. C'est pour cette raison qu'on regarde aussi la largeur moyenne des intervalles :

largeur = moyenne(borne haute − borne basse)

On cherche donc un compromis entre le taux d'inclusion et la largeur. Le score de Winkler permet de mesurer ce compromis en un seul nombre (Winkler, 1972). Pour une galaxie, avec un intervalle [l, u] visé à (1 − α) (avec α la part de galaxies qu'on accepte de voir en dehors de l'intervalle et donc 1 − α le taux d'inclusion souhaité) :

- si z_vrai est dans l'intervalle : W = u − l
- si z_vrai est en dessous : W = u − l + (2/α) × (l − z_vrai)
- si z_vrai est au-dessus : W = u − l + (2/α) × (z_vrai − u)

Une galaxie ratée est donc fortement pénalisée, d'autant plus que son redshift est loin de l'intervalle (plus α est petit, plus la pénalité est grande). On fait ensuite la moyenne sur toutes les galaxies. Ainsi, plus le score est petit, meilleur est l'intervalle. Cette métrique est la seule qui utilise, en plus des données, une valeur α qui doit être définie entre 0 et 1. Le score en lui-même ne permet pas de dire si l'intervalle est bon ou non. C'est pourquoi, cette métrique sert principalement, pour les mêmes données d'entrée et le même α, à comparer des modèles entre eux.

On calcule aussi la MAE et la RMSE seulement sur les galaxies dont le vrai redshift est en dehors de l'intervalle. Ces deux métriques sont respectivement nommées oob_mae et oob_rmse (« oob » pour « out of bounds »). L'erreur est mesurée entre le vrai redshift et le centre de l'intervalle, puis divisée par le nombre total de galaxies. On peut donc les comparer directement à la MAE et à la RMSE : plus elles en sont proches, plus l'erreur vient des galaxies ratées par l'intervalle.

### 5.3 Perte vs métrique

La fonction de perte et les métriques servent toutes les deux à mesurer l'erreur du réseau, mais elles n'ont pas le même rôle.

La fonction de perte sert à l'apprentissage. Elle est calculée sur chaque batch, et le réseau modifie ses poids pour la faire baisser. Pour cela, on utilise la descente de gradient, c'est-à-dire qu'on calcule la dérivée de la perte par rapport à chaque poids, ce qui indique dans quel sens les modifier pour réduire l'erreur. C'est pour cette raison que la fonction de perte doit être dérivable. Dans notre code, elle est calculée sur les valeurs normalisées du redshift, entre −1 et 1.

Les métriques servent à juger un modèle. Elles sont calculées une seule fois sur tout un jeu de données, à la fin de chaque epoch, et n'ont pas besoin d'être dérivables. On les calcule sur les vraies valeurs du redshift, après la dénormalisation, pour pouvoir les interprétées et les comparées aux résultats des autres recherches (celles de nos référents).

La métrique principale que nous cherchons à minimiser est le σ_MAD. Or il se calcule sur des médianes, et ces médianes se dérivent mal. Ainsi, même si on cherche à obtenir le plus petit σ_MAD possible, il est difficile de l'utiliser comme perte. Cependant, il reste très utile pour évaluer les prédictions.

## 6. Données

### 6.1 Origine des données

(Antho)
galaxies simulées, espace latent 1024 dimensions, fichiers utilisés

### 6.2 Exploration

(Antho)
valeurs manquantes, doublons, distribution de z, différences entre les jeux

### 6.3 Découpage train / test / validation

(Antho)
80/20 avec random_split (seed 42) + fichier de validation à part, à quoi sert chaque jeu

## 7. Méthodologie

### 7.1 Normalisation et dénormalisation

(Gab)
min-max entre -1 et 1, min/max de x sur les 2 fichiers et de y sur le train, on dénormalise avant les métriques

### 7.2 Entraînement

(Gab)
optimiseur, scheduler, batch size, epochs, CPU / GPU

### 7.3 Vérification du code

(Gab)
tests avec des données simulées dont on connait les min/max

## 8. Résultats

(tous)

### 8.1 Performances du réseau

tableau sigma_MAD / ir / largeur sur les 3 jeux

### 8.2 Courbes d'apprentissage

loss et métriques au fil des epochs

### 8.3 Analyse des intervalles

couverture et largeur selon z

## 9. Discussion et limites

(tous)
pas de galaxies lointaines dans la validation, entraînement sur CPU, une seule seed

## 10. Conclusion et perspectives

(tous)

---

## Bibliographie

(tous)

## Annexes

A. Lien du git

B. Qui a fait quoi

C. Hyperparamètres (config complète)