---
title: "3.3 ML Clustering - DBSCAN"
description: "Découvre DBSCAN, un algorithme de clustering basé sur la densité qui trouve des clusters de toutes formes et détecte le bruit, et règle ses hyperparamètres avec scikit-learn."
show_toc: true
---

## Objectifs

- Comprendre le fonctionnement de DBSCAN, un clustering basé sur la densité
- Comprendre le rôle des hyperparamètres epsilon et `min_samples`
- Utiliser DBSCAN dans scikit-learn et repérer le bruit dans ses prédictions

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "3.2 ML Clustering - Clustering hiérarchique"](https://simplonco.github.io/data-3-2-ml-clustering-clustering-hierarchique/)

## Introduction

Dans cette ressource, tu vas découvrir les bases de **DBSCAN** (_Density-Based Spatial Clustering of Applications with Noise_, soit « clustering spatial basé sur la densité, pour des applications avec du bruit ») et ce qui le distingue d'autres algorithmes de clustering comme le K-means et le clustering hiérarchique.

## Qu'est-ce que DBSCAN ?

DBSCAN est un algorithme de clustering qui crée des clusters à partir des zones de l'espace où se trouvent les données. Son rôle principal est de déterminer si chaque point appartient à un ***cluster*** ou s'il doit être considéré comme du ***bruit*** (_noise_).

Le ***bruit*** désigne les points d'un dataset qui sont des irrégularités ou des valeurs aberrantes (_outliers_), comme celles dont tu as entendu parler dans la ressource 1.1. Par exemple, imagine un dataset qui contient les nombres suivants : [1, 1, 2, 3, 2.5, 1.75, 35]. Dans ce petit exemple, on voit bien que 35 est une valeur aberrante. Elle peut venir de plusieurs causes (une erreur de saisie, une mauvaise lecture de la base de données, etc.), ce qui est très courant avec des données réelles. Ici, 35 serait très probablement considéré comme du ***bruit***.

Revenons à DBSCAN ! Son gros atout est de pouvoir découvrir des clusters de formes et de tailles différentes. Le clustering basé sur la densité, comme DBSCAN, repose sur l'idée qu'un cluster est une zone continue où les points sont denses, séparée des autres clusters par des zones où les points sont rares. Pour voir comment cela fonctionne, regarde l'animation suivante :

![](images/dbscan-animation.gif)

Le fonctionnement de l'algorithme se découpe en 6 étapes :

1. Avant de lancer l'algorithme, il faut fixer deux hyperparamètres : **epsilon** et **`min_samples`**. ***Epsilon*** est le rayon du « voisinage » circulaire autour d'un point : il détermine à partir de quand deux points sont assez proches pour être considérés comme similaires et appartenir au même cluster. Si epsilon est très petit, seuls les points très proches les uns des autres seront regroupés ; s'il est très grand, même des points éloignés seront regroupés. ***`min_samples`*** est le nombre minimal de points (le point lui-même compris) qui doivent se trouver dans ce rayon pour qu'un point soit un **point cœur** (_core point_), c'est-à-dire un point situé dans une zone dense. Ce n'est pas la taille minimale d'un cluster.
1. On choisit un point de départ au hasard dans le dataset et on trace un cercle de rayon epsilon autour de lui.
1. Si le nombre de points dans ce cercle est **supérieur ou égal** à `min_samples`, ce point est un point cœur : tous les points du cercle sont rattachés au même cluster. On choisit ensuite un autre point de ce nouveau cluster, on trace un cercle autour de lui et on recommence (on compte les points dans le cercle, on agrandit le cluster s'il y en a assez, on choisit un nouveau point, etc.). On répète jusqu'à ce que tous les points du cluster aient été visités.
1. Si au contraire le nombre de points est **inférieur** à `min_samples`, le point est **provisoirement** étiqueté comme « bruit ». Il pourra plus tard être rattaché à un cluster comme **point de bordure** (_border point_), s'il se trouve dans le cercle d'un point cœur. On passe alors à un autre point jamais visité.
1. Quand le cluster en cours ne peut plus s'agrandir, on visite un nouveau point au hasard, jamais visité, et on répète les étapes 3 et 4 jusqu'à créer un nouveau cluster.
1. On répète ce processus jusqu'à ce que tous les points du dataset aient été visités. À la fin, chaque point appartient à un cluster ou est considéré comme du « bruit ».

### Pourquoi utiliser DBSCAN ?

Voici quelques avantages de DBSCAN par rapport à d'autres algorithmes de clustering :

- Contrairement au K-means, tu n'as pas besoin de fixer à l'avance le nombre de clusters.
- Les valeurs aberrantes sont faciles à repérer : ce sont les points qui n'appartiennent à aucun cluster.
- Il peut créer des clusters de formes et de tailles différentes, ce qui fonctionne généralement mieux sur des données réelles.

Pour voir comment les résultats de DBSCAN diffèrent de ceux du K-means, regarde l'image ci-dessous :

![](images/dbscan-vs-kmeans.png)

### À consulter absolument

**DBSCAN - Tout ce qu'il faut savoir**

Suis ce tutoriel complet pour en savoir plus sur DBSCAN, son fonctionnement et son utilisation en Python (en anglais). Si tu ne devais lire ou regarder qu'une seule ressource, ce serait celle-ci !

[https://www.kdnuggets.com/2020/04/dbscan-clustering-algorithm-machine-learning.html](https://www.kdnuggets.com/2020/04/dbscan-clustering-algorithm-machine-learning.html)
{:.alert-info}

**DBSCAN - Explication**

The Data Post : une introduction visuelle à DBSCAN, qui déroule l'algorithme pas à pas (en anglais).

[https://www.youtube.com/watch?v=_A9Tq6mGtLI](https://www.youtube.com/watch?v=_A9Tq6mGtLI)

## Challenge

Dans ce challenge, tu vas utiliser le dataset Iris pour voir comment utiliser DBSCAN et visualiser l'effet de différents hyperparamètres (epsilon et `min_samples`).

Fais une copie de [ce notebook](https://colab.research.google.com/github/simplonco/data-3-3-ml-clustering-dbscan/blob/main/challenge.ipynb) et réalise le challenge.

Tu trouveras aussi tous les exercices du notebook ci-dessous.

Tu vas appliquer DBSCAN au célèbre dataset Iris pour regrouper les fleurs selon la longueur et la largeur de leurs pétales. En général, le clustering utilise toutes les colonnes, mais pour pouvoir visualiser le résultat, tu n'en utiliseras que deux dans cet exercice.

```python
# Importe les bibliothèques nécessaires
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import DBSCAN
```

### 1. Charger le dataset

Charge le dataset avec `sns.load_dataset('iris')`. Dans la colonne `species`, remplace `setosa`, `versicolor` et `virginica` par `0`, `1` et `2` respectivement : toutes les observations dont l'espèce est `setosa` doivent maintenant avoir l'espèce `0`, etc.

### 2. Séparer le dataset en X et y

Tu n'utiliseras que `petal_length` et `petal_width` pour regrouper les observations, afin de voir à quel point les espèces (`species`) se ressemblent ou se distinguent. Comme il s'agit de clustering, inutile de découper en jeux d'entraînement, de validation et de test : sépare seulement `X` et `y`.

### 3. Afficher les points d'origine

Avec Matplotlib, affiche les points d'origine avec une couleur différente pour chaque espèce, `petal_length` sur l'axe X et `petal_width` sur l'axe Y. Par exemple, toutes les observations avec `species == 0` en rouge, toutes celles avec `species == 1` en bleu, etc.

### 4. DBSCAN avec les paramètres par défaut

Avec les paramètres par défaut de DBSCAN dans scikit-learn, regroupe les observations et affiche la prédiction de chaque observation. Par exemple, le résultat devrait ressembler à `[0, 0, 1, 1, 2, 2, ...]`.

### 5. Afficher les clusters prédits

À partir de ces prédictions, affiche les clusters prédits avec Matplotlib.

### 6. DBSCAN avec epsilon = 0.2 et min_samples = 5

Choisis maintenant un epsilon de `0.2` et un `min_samples` de `5`, puis refais les prédictions. Si tu ne te souviens plus de ce que représentent ces hyperparamètres, relis le début de cette ressource pour bien comprendre ce qui change.

### 7. Que représente -1 ?

Dans ces prédictions, que représente selon toi `-1` ? Rappelle-toi : les seuls labels que tu as attribués aux espèces sont 0, 1 et 2. Un indice : quelles sont les deux choses que DBSCAN cherche à déterminer (elles sont citées dans cette ressource) ?

### 8. Afficher les nouveaux clusters prédits

Affiche maintenant les clusters prédits avec epsilon = 0.2 et min_samples = 5.

Tu as maintenant, normalement, une bonne compréhension de ce qu'est DBSCAN, de son utilisation avec scikit-learn et de l'énorme différence que peuvent faire les hyperparamètres sur le résultat d'un clustering.

Dans un monde idéal, il existerait un jeu d'hyperparamètres qui donne _toujours_ le meilleur résultat sur n'importe quel dataset. Malheureusement, ce n'est pas le cas...

Encore une fois : les algorithmes de clustering s'appliquent généralement à _**toutes**_ les colonnes du dataset. Dans cet exercice, tu n'en as utilisé que 2 pour pouvoir visualiser facilement les résultats.

### Critères de réussite

- DBSCAN est appliqué avec les paramètres par défaut, puis avec `eps=0.2` et `min_samples=5`.
- Les clusters et le bruit sont visualisés sur un graphique.
- Tu sais expliquer le rôle d'epsilon et de `min_samples`, et ce que représente le label `-1`.

---

[Voir la solution](solution){:.alert-info}
