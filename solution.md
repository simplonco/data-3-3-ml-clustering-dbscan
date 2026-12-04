---
title: "3.3 ML Clustering - DBSCAN - Solution"
description: "Découvre DBSCAN, un algorithme de clustering basé sur la densité qui trouve des clusters de toutes formes et détecte le bruit, et règle ses hyperparamètres avec scikit-learn."
show_toc: true
parent: "3.3 ML Clustering - DBSCAN"
---

Voici une solution pour chaque exercice du [notebook du challenge](https://colab.research.google.com/github/simplonco/data-3-3-ml-clustering-dbscan/blob/main/challenge.ipynb). Ce n'est pas la seule possible : si tu obtiens les mêmes clusters, ton code est tout aussi valable !

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import DBSCAN
```

## 1. Charger le dataset

> Charge le dataset avec `sns.load_dataset('iris')`. Dans la colonne `species`, remplace `setosa`, `versicolor` et `virginica` par `0`, `1` et `2` respectivement.

```python
data = sns.load_dataset('iris')

data['species'] = data['species'].map({'setosa': 0, 'versicolor': 1, 'virginica': 2})
print(data['species'].value_counts())
```

Sortie :

```text
species
0    50
1    50
2    50
Name: count, dtype: int64
```

## 2. Séparer le dataset en X et y

> N'utilise que `petal_length` et `petal_width` dans `X`, et l'espèce dans `y`.

```python
X = data[['petal_length', 'petal_width']]
y = data['species']
print(X.shape, y.shape)
# (150, 2) (150,)
```

## 3. Afficher les points d'origine

> Affiche les points d'origine avec une couleur différente pour chaque espèce, `petal_length` sur l'axe X et `petal_width` sur l'axe Y.

```python
colors = {0: 'red', 1: 'blue', 2: 'green'}

plt.scatter(X['petal_length'], X['petal_width'], c=y.map(colors))
plt.xlabel('petal_length')
plt.ylabel('petal_width')
plt.title('Species')
plt.show()
```

Les fleurs `setosa` (en rouge) sont nettement à part, avec de petits pétales. Les `versicolor` (en bleu) et les `virginica` (en vert) sont proches les unes des autres et se chevauchent un peu.

## 4. DBSCAN avec les paramètres par défaut

> Avec les paramètres par défaut de DBSCAN dans scikit-learn, regroupe les observations et affiche la prédiction de chaque observation.

```python
model = DBSCAN()
predictions = model.fit_predict(X)
print(predictions)
```

Les paramètres par défaut sont `eps=0.5` et `min_samples=5`. Pour compter les observations de chaque cluster :

```python
print(np.unique(predictions, return_counts=True))
# (array([0, 1]), array([ 50, 100]))
```

DBSCAN ne trouve que 2 clusters : les 50 fleurs `setosa`, et les 100 autres. Avec un epsilon de 0.5, les pétales des `versicolor` et des `virginica` sont assez proches pour former une seule zone dense.

## 5. Afficher les clusters prédits

> À partir de ces prédictions, affiche les clusters prédits avec Matplotlib.

```python
plt.scatter(X['petal_length'], X['petal_width'], c=predictions, cmap='viridis')
plt.xlabel('petal_length')
plt.ylabel('petal_width')
plt.title('DBSCAN (eps=0.5, min_samples=5)')
plt.show()
```

## 6. DBSCAN avec epsilon = 0.2 et min_samples = 5

> Choisis un epsilon de `0.2` et un `min_samples` de `5`, puis refais les prédictions.

```python
model = DBSCAN(eps=0.2, min_samples=5)
predictions = model.fit_predict(X)
print(predictions)
```

```python
print(np.unique(predictions, return_counts=True))
# (array([-1,  0,  1,  2]), array([30, 50, 58, 12]))
```

Avec un voisinage plus petit, DBSCAN trouve maintenant 3 clusters (de 50, 58 et 12 observations), et 30 observations reçoivent le label `-1`.

## 7. Que représente -1 ?

> Dans ces prédictions, que représente selon toi `-1` ?

DBSCAN cherche à déterminer deux choses : un point appartient-il à un **cluster**, ou est-ce du **bruit** ? Le label `-1` correspond au bruit : ces observations ont moins de `min_samples` voisins dans un rayon `eps` (ce ne sont pas des points cœurs), et elles ne sont pas assez proches d'un point cœur pour rejoindre son cluster comme point de bordure.

## 8. Afficher les nouveaux clusters prédits

> Affiche les clusters prédits avec epsilon = 0.2 et min_samples = 5.

```python
plt.scatter(X['petal_length'], X['petal_width'], c=predictions, cmap='viridis')
plt.xlabel('petal_length')
plt.ylabel('petal_width')
plt.title('DBSCAN (eps=0.2, min_samples=5)')
plt.show()
```

Le cluster des `setosa` ne change pas. En revanche, les grands pétales sont maintenant répartis entre un gros cluster et un petit, et les points isolés (22 fleurs `virginica` et 8 `versicolor`) sont étiquetés comme du bruit. Aucun des deux réglages ne retrouve exactement les 3 espèces : le choix de `eps` et de `min_samples` a un impact énorme sur le résultat.
