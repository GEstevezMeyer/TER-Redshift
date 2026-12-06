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

(Donia)
c'est quoi le redshift, pourquoi on le mesure, spectro = cher et long, d'où les photo-z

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

### 5.1 Précision : sigma_MAD, biais, outliers, MAE, RMSE, Winkler

(Donia)
formules avec dz = (z_pred - z_true) / (1 + z_true), comment les lire, valeurs dans les articles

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