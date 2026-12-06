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
contexte, problématique, objectifs, plan

## 2. Contexte

### 2.1 Le redshift : photométrie contre spectroscopie

En astrophysique, le décalage vers le rouge, aussi appelé redshift est un phénomène qui vient de l'expansion de l'Univers. Quand la lumière d'une galaxie lointaine voyage jusqu'à nous, l'espace qu'elle traverse s'étire, et sa longueur d'onde s'allonge progressivement avec lui. Les raies du spectre de la galaxie se retrouvent alors "décalées vers le rouge". On note ce décalage z. Le redshift est directement lié à la distance de la galaxie : plus z est grand, plus la galaxie est loin. Cette mesure de distance est utilisée dans beaucoup de domaines, de l'étude de la formation et de l'évolution des galaxies jusqu'à la cosmologie de précision (Salvato et al., 2019 ; Newman & Gruen, 2022).

La méthode classique pour mesurer ce z est la spectroscopie. On décompose la lumière de la galaxie en un spectre détaillé, et on repère la position des raies. Cette méthode est très précise mais coûte cher et demande beaucoup de temps d'observation, ce qui la rend impossible à utiliser pour les centaines de millions de galaxies des grands relevés.

C'est pour cette raison que le redshift photométrique, ou photo-z intervient. Au lieu d'un spectre complet, on prend simplement des images du ciel à travers quelques filtres de couleur assez larges, ce qui permet d'observer un très grand nombre de galaxies en même temps. Cependant, le redshift obtenu est moins précis que celui obtenu avec un spectre les images contiennent moins d'informations. L'objectif est donc de trouver des méthodes qui estiment z le mieux possible à partir des images.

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

Pour savoir si notre réseau prédit bien, on utilise plusieurs métriques. Notre réseau donne un intervalle pour chaque galaxie, avec une borne basse et une borne haute, donc on doit vérifier deux choses : est-ce que la prédiction est proche du vrai redshift, et est-ce que l'intervalle est de bonne qualité.

### 5.1 Mesure de la précision

Pour mesurer la précision, plusieurs métriques ont été mises en place : σ_MAD, biais, outliers, MAE et RMSE. Pour cela, on prend comme prédiction le centre de l'intervalle, c'est-à-dire la moyenne de la borne basse et de la borne haute et on calcule pour chaque galaxie l'erreur normalisée :

Δz = (z_prédit − z_vrai) / (1 + z_vrai)

On divise par (1 + z_vrai) car l'erreur attendue grandit naturellement avec le redshift : (1 + z) est le facteur d'étirement de la lumière de la galaxie. Cela permet de comparer de la même façon les erreurs sur les galaxies proches et sur les galaxies lointaines (Treyer et al., 2025). C'est à partir de ces erreurs normalisées que le σ_MAD, le biais et les outliers sont calculés.

La métrique principale est le σ_MAD :

σ_MAD = 1,4826 × médiane( | Δz − médiane(Δz) | )

Elle mesure la dispersion des erreurs. On utilise des médianes plutôt que des moyennes, car la médiane est peu sensible aux valeurs extrêmes : quelques très grosses erreurs ne la font presque pas bouger.
Le facteur 1,4826 sert à ce que, si les erreurs suivent une loi normale, le σ_MAD soit égal à son écart-type. Ainsi, plus le σ_MAD est petit, plus les prédictions sont précises (Treyer et al., 2025).

Le biais :

b = Med( ∆z )

Le biais est donc la médiane des erreurs normalisées. Il indique si le réseau a tendance à surestimer (biais positif) ou à sous-estimer (biais négatif) le redshift. Les outliers sont les galaxies pour lesquelles |Δz| > 0,15, c'est-à-dire les prédictions complètement fausses (Treyer et al., 2025). On regarde leur proportion, car le σ_MAD ne les voit presque pas.

Enfin, on calcule aussi la MAE (l'erreur absolue moyenne) et la RMSE (la racine de l'erreur quadratique moyenne) entre la prédiction et le vrai redshift. Comme pour le σ_MAD, ces deux erreurs doivent être les plus petites possible. La RMSE donne plus de poids aux grosses erreurs, car elles sont mises au carré. Si la RMSE est beaucoup plus grande que la MAE, cela veut dire que quelques galaxies ont des erreurs importantes.


### 5.2 Qualité des intervalles : taux d'inclusion, largeur, Winkler

(Donia)
formules, couverture visée, compromis couverture / largeur

### 5.3 Perte vs métrique

(Donia)
la perte sert à apprendre (par batch), la métrique sert à juger le modèle (sur tout le jeu)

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