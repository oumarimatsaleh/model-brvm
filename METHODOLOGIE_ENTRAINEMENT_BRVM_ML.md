# Méthodologie d'Entraînement — Modèles ML BRVM
## Cahier de Charge Technique Approfondi

> **Projet** : Prédiction du palmarès BRVM (Bourse Régionale des Valeurs Mobilières)
> **Modèles** : 6 horizons — 3j, 1sem, 1m, 3m, 6m, 12m
> **Algorithme** : XGBoost (Régression + Classification)
> **Date** : Avril 2026

---

## Table des Matières

1. [Philosophie Générale](#1-philosophie-générale)
2. [Sources de Données](#2-sources-de-données)
3. [Principes Communs à Tous les Modèles](#3-principes-communs-à-tous-les-modèles)
4. [Modèle 3 Jours — Microstructure](#4-modèle-3-jours--microstructure)
5. [Modèle 1 Semaine — Microstructure](#5-modèle-1-semaine--microstructure)
6. [Modèle 1 Mois — Momentum Court](#6-modèle-1-mois--momentum-court)
7. [Modèle 3 Mois — Momentum Moyen](#7-modèle-3-mois--momentum-moyen)
8. [Modèle 6 Mois — Fondamental + Tendance](#8-modèle-6-mois--fondamental--tendance)
9. [Modèle 12 Mois — Fondamental Long Terme](#9-modèle-12-mois--fondamental-long-terme)
10. [Comparaison des Approches](#10-comparaison-des-approches)
11. [Résultats et Métriques Finales](#11-résultats-et-métriques-finales)
12. [Limites et Précautions](#12-limites-et-précautions)

---

## 1. Philosophie Générale

### 1.1 Pourquoi des modèles différents par horizon ?

La BRVM est un marché **atypique** comparé aux grandes bourses mondiales :

| Caractéristique | NYSE / Euronext | BRVM |
|---|---|---|
| Nombre d'actions | Milliers | ~47 |
| Volume journalier | Milliards | Faible |
| HFT (trading haute fréquence) | Oui | Non |
| Arbitrageurs | Oui | Non |
| Prix en temps réel | Oui | Cotation unique/jour |
| Déséquilibres de prix | Corrigés en secondes | Persistent 3-5 jours |

Cette particularité implique que **les signaux varient radicalement selon l'horizon** :

- **Sur 3 jours** : les fondamentaux (PER, croissance) sont totalement inutiles. Ce qui compte, c'est le flux d'ordres du jour, le volume inhabituel, l'inertie de prix.
- **Sur 12 mois** : les signaux microstructure sont du bruit. Ce qui compte, c'est la solidité financière de l'entreprise, sa valorisation relative, sa tendance longue.

C'est pourquoi on ne peut pas avoir **un seul modèle** pour tous les horizons.

### 1.2 Ce qu'on prédit : l'alpha, pas le bêta

On ne prédit **pas** le rendement absolu d'une action.

On prédit la **surperformance relative** par rapport au marché (BRVMTR) :

```
alpha = rendement_action - rendement_BRVMTR
```

**Pourquoi ?**

Si le marché monte de +5% et toutes les actions montent de +5%, un modèle qui prédit "+5%" a l'air bon mais ne sert à rien — on ne sait toujours pas lesquelles choisir.

En prédisant l'alpha, on cherche **les actions qui feront mieux que le marché**, indépendamment de la direction générale.

### 1.3 Ce qu'on classe : des rangs, pas des niveaux

On n'entraîne pas le modèle à prédire "SGBC va gagner +7.3%". C'est impossible.

On l'entraîne à **ordonner les actions** : "SGBC sera probablement dans le top 20% des actions ce mois-ci".

```python
# Transformation clé : rank normalisé [0, 1]
TARGET_TRAIN = rank(alpha, par_date) / n_actions
```

Concrètement : si on a 45 actions un lundi, la meilleure action de la semaine reçoit le rang 1.0, la moins bonne reçoit 0.02, les médianes reçoivent 0.5.

Le modèle apprend à **différencier** les actions entre elles — c'est le vrai signal utile.

---

## 2. Sources de Données

### 2.1 Données OHLCV — Prix et Volume

**Source** : SGI (Société de Gestion et d'Intermédiation) via l'API BRVM  
**Fichiers** :
- `dataset_sgi_3d_*.csv` — rendements forward 3 jours
- `dataset_sgi_7d_*.csv` — rendements forward 7 jours
- `dataset_sgi_30d_*.csv` — rendements forward 30 jours
- `dataset_sgi_90d_*.csv` — rendements forward 90 jours
- `dataset_sgi_180d_*.csv` — rendements forward 180 jours
- `dataset_sgi_365d_*.csv` — rendements forward 365 jours

**Colonnes** : `symbol, date, close_price, volume, past_variation_7d, target_future_variation_Nd`

**Période** : 1998 → 2026 (mais les modèles n'utilisent que 2000→ )

### 2.2 Données Enrichies — Indicateurs Techniques

**Fichier** : `dataset_enrichi_1m_latest.csv`  
**Généré par** : `prepare_data_1m.py` (GitHub Actions quotidien)

**Colonnes clés** :
```
date, symbol, open, high, low, close_price, volume
market_ret_1d, market_ret_5d, market_ret_20d     ← rendements BRVMTR
market_vol_20d, market_zscore, market_rsi         ← contexte marché
atr_14_real, atr_28_real, hl_ratio, close_vs_hl  ← structure de bougie
```

### 2.3 Données Fondamentales

**Fichier** : `fundamentals_brvm.csv`  
**Colonnes** : `PER, dividende, capitalisation_boursiere, chiffre_affaires, ...`

**Règle anti-lookahead bias** : pour les observations de l'année Y, on utilise uniquement les fondamentaux de l'année **Y-1**.

```python
# Fondamentaux année Y-1 (jamais les données futures)
df['annee'] = df['date'].dt.year - 1
df = df.merge(hist_fundamentals, on=['symbol', 'annee'], how='left')
```

Sans cette règle, le modèle "verrait" les résultats annuels avant leur publication — ce qui est impossible en trading réel.

---

## 3. Principes Communs à Tous les Modèles

### 3.1 Pipeline général

```
Données brutes
    │
    ▼
Fusion OHLCV + Enrichi + Fondamentaux
    │
    ▼
Suppression volume = 0 (jours sans échanges)
    │
    ▼
Calcul alpha (target_action - BRVMTR_forward_N)
    │
    ▼
Filtre liquidité (sur données train uniquement)
    │
    ▼
Normalisation par rang croisé par date
    │
    ▼
Feature Engineering (différent selon horizon)
    │
    ▼
Sélection features (Mutual Information)
    │
    ▼
Split temporel strict (train ≤ 2020-12-31 / test > 2020-12-31)
    │
    ▼
Entraînement XGBoost (Reg + Clf)
    │
    ▼
Walk-Forward Validation
    │
    ▼
Palmarès + Sauvegarde Bundle
```

### 3.2 Suppression des jours sans volume

Sur la BRVM, beaucoup de jours ont `volume = 0` (l'action n'a pas été échangée). Ces jours sont supprimés car :
- Il n'y a pas de vrai prix de marché
- Ils pollueraient les indicateurs techniques (EMA, RSI...)
- On ne peut pas acheter/vendre ces jours-là

```python
zero_vol = df['volume'] <= 0
last_obs_idx = df.groupby('symbol')['date'].idxmax()
# On garde la dernière observation même si volume=0 (pour les prédictions actuelles)
df = df[~zero_vol | df.index.isin(last_obs_idx)]
```

### 3.3 Construction de la cible alpha

```python
# BRVMTR forward : somme des log-returns sur N jours
mkt_daily = df[['date', 'market_ret_1d']].drop_duplicates('date')
mkt_fwd_N = mkt_daily.rolling(N, min_periods=N//2).sum()  # rolling inversé

# Alpha = rendement action - rendement marché
target_relative = target_Nj - (exp(mkt_fwd_N) - 1) * 100
```

### 3.4 Filtre de liquidité

On n'entraîne le modèle que sur les actions qui ont été **suffisamment actives** sur la période d'entraînement. Une action qui n'est cotée que 2% du temps n'a pas assez d'historique fiable.

```python
# Ratio = (jours où l'action a été cotée) / (total jours de bourse)
liq_ratio = nb_jours_actif / total_jours_bourse

# Seuil différent selon horizon (plus tolérant sur les horizons courts)
```

| Horizon | Seuil liquidité | Actions retenues |
|---------|----------------|-----------------|
| 3j      | 5%             | 45/47            |
| 1sem    | 5%             | 45/47            |
| 1m      | 12%            | 44/47            |
| 3m      | 10%            | 44/47            |
| 6m      | 8%             | 44/47            |
| 12m     | 6%             | 45/47            |

> **Important** : le filtre s'applique uniquement sur les données d'**entraînement**. En prédiction, on prédit toutes les actions même les moins liquides (avec un flag `liquide: false`).

### 3.5 Normalisation par rang croisé (FIX critique)

C'est la transformation la plus importante du projet.

**Problème sans cette transformation** : XGBoost converge vers une constante. Sur 45 actions le même jour, il prédit `score=0.743` pour tout le monde. Le Spearman est alors ≈ 0 (impossible d'ordonner des valeurs identiques).

**Avec la transformation** :

```python
# Par date, on calcule le rang percentile de chaque action
TARGET_RANK = df.groupby('date')['target_relative'].rank(pct=True, method='average')

# Résultat : chaque date a des valeurs réparties entre 0 et 1
# Action top performer ce jour → 0.97
# Action médiane ce jour      → 0.50
# Action pire performer       → 0.02
```

XGBoost apprend maintenant à **différencier** les actions, pas à prédire un niveau absolu.

### 3.6 Sélection de features par Information Mutuelle

Pour chaque modèle, on calcule l'Information Mutuelle (IM) entre chaque feature candidate et la cible, **sur les données d'entraînement uniquement**.

```python
from sklearn.feature_selection import mutual_info_regression

mi = mutual_info_regression(X_train, y_train, random_state=42)

# On garde les TOP_K features avec MI > 1% du max
SELECTED = mi_series[mi_series > mi_series.max() * 0.01].head(TOP_K)
```

| Horizon | TOP_K features |
|---------|---------------|
| 3j      | 15            |
| 1sem    | 15            |
| 1m → 12m| 20            |

### 3.7 Split temporel strict

```
Toutes les données disponibles (2000 → 2026)
├── TRAIN : date ≤ 2020-12-31   (environ 20 ans)
└── TEST  : date > 2020-12-31   (environ 5 ans — jamais vu pendant l'entraînement)
```

**Règle absolue** : aucune donnée postérieure à fin 2020 ne touche l'entraînement.

### 3.8 Deux modèles XGBoost en parallèle

Pour chaque horizon, on entraîne **deux modèles simultanément** :

| Modèle | Type | Cible | Usage |
|--------|------|-------|-------|
| `reg` | XGBRegressor | Rang normalisé [0,1] | Score de surperformance estimée |
| `clf` | XGBClassifier | 1 si rang > 0.5, 0 sinon | Probabilité de surperformer le médian |

**Score final** :
```python
score = rank(pred_alpha) * 0.60 + rank(prob_hausse) * 0.40
```

Le score combine les deux signaux (60% régression, 40% classification) après re-normalisation par rang.

### 3.9 Bundle Joblib — Format de sauvegarde

Chaque modèle est sauvegardé dans un fichier `.joblib` auto-contenu :

```python
bundle = {
    'reg':              modele_regression,
    'clf':              modele_classification,
    'features':         liste_features_selectionnees,
    'liquid_symbols':   actions_liquides,
    'illiquid_symbols': actions_illiquides,
    'sector_map':       dictionnaire_secteurs,
    'horizon':          'target_3j',
    'horizon_days':     3,
    'trained_at':       '20260409_0043',
    'cutoff_train':     '2020-12-31',
    'evaluation': {
        'test_set':     {spearman, accuracy, f1, auc_roc},
        'walk_forward': {spearman_mean, spearman_std, pct_positif, n_splits}
    }
}
```

L'API charge ces 6 bundles au démarrage — elle n'a besoin d'aucune autre information.

---

## 4. Modèle 3 Jours — Microstructure

### 4.1 Philosophie

Sur 3 jours, les fondamentaux sont **totalement irrelevants**. Personne ne révise son analyse d'un bilan annuel en 3 jours.

Ce qui compte sur un marché peu liquide comme la BRVM :
- **Volume inhabituel** → un gros acteur est entré. Sur un marché sans HFT, ce signal persiste 3-5 jours.
- **Inertie de prix** → une action qui monte 3 jours de suite sur la BRVM continuera probablement (pas de hedge fund pour l'arbitrer).
- **Position dans la bougie** → clôture en haut de la bougie = pression acheteuse.
- **Effets calendaires** → le lundi BRVM se comporte différemment du vendredi.

### 4.2 Construction de la cible

```python
# Rendement forward 3 jours de trading
target_3j = (close_price.shift(-3) / close_price - 1) * 100

# BRVMTR forward 3 jours (somme des log-returns journaliers)
mkt_fwd3 = mkt_daily.iloc[::-1].rolling(3, min_periods=2).sum().iloc[::-1]

# Alpha
target_relative = target_3j - (exp(mkt_fwd3) - 1) * 100
```

### 4.3 Feature Engineering — Microstructure

#### A. Signaux de Volume (signal #1 sur marché étroit)

```python
v5  = volume.rolling(5).mean()
v10 = volume.rolling(10).mean()
v20 = volume.rolling(20).mean()

volume_spike_5  = volume / (v5  + 1e-9)   # volume vs sa propre moyenne 5j
volume_spike_10 = volume / (v10 + 1e-9)   # volume vs sa propre moyenne 10j
volume_spike_20 = volume / (v20 + 1e-9)   # volume vs sa propre moyenne 20j
volume_trend_3j = v.rolling(3).mean() / (v10 + 1e-9)  # accélération récente
volume_x_ret    = volume_spike_20 * ret_1d.clip(-0.1, 0.1)  # volume × direction
log_volume      = log(1 + volume)
```

**Pourquoi le volume est-il si important sur la BRVM ?**

Sur NYSE, un volume élevé peut signifier n'importe quoi (HFT, market-making, arbitrage). Sur la BRVM, un volume ×5 au-dessus de la normale signifie qu'**un vrai acteur** a décidé d'acheter massivement. Ce signal persiste car il n'y a personne pour l'arbitrer immédiatement.

#### B. Inertie de Prix (spécifique BRVM)

```python
# Retours courts
ret_1d = close.pct_change(1)
ret_2d = close.pct_change(2)
ret_3d = close.pct_change(3)
ret_5d = close.pct_change(5)

# Streak : nombre de jours consécutifs dans la même direction
# streak = +3 → 3 jours de hausse consécutifs = forte inertie
direction = sign(ret_1d)
# (algorithme de comptage des séquences)

streak          # valeur signée : +N hausse, -N baisse
streak_abs      # intensité du streak
streak_positive # 1 si en streak haussier, 0 sinon

# Position vs plus haut/bas récent (cassures)
hi_3j_ratio = close / close.rolling(3).max()  # proche du sommet 3j ?
hi_5j_ratio = close / close.rolling(5).max()  # proche du sommet 5j ?
lo_3j_ratio = close / close.rolling(3).min()
lo_5j_ratio = close / close.rolling(5).min()
```

#### C. Structure de Bougie

```python
hl_ratio    = (high - low) / close          # amplitude de la bougie
close_vs_hl = (close - low) / (high - low)  # position dans la bougie [0,1]
body_ratio  = (close - open) / (high - low) # corps vs mèches
upper_shadow = (high - close) / (high - low)
lower_shadow = (close - low) / (high - low)
gap_open    = (open - close.shift(1)) / close.shift(1)  # gap d'ouverture
```

Un `close_vs_hl = 0.9` signifie que le prix a clôturé dans le top 10% de l'amplitude journalière → signal haussier fort.

#### D. Indicateurs Courts Adaptés

```python
# EMA très courtes (pas de SMA 200 — inutile sur 3 jours !)
ema3  = close.ewm(span=3).mean()
ema5  = close.ewm(span=5).mean()
ema10 = close.ewm(span=10).mean()

price_vs_ema3  = close / ema3  - 1
price_vs_ema5  = close / ema5  - 1
price_vs_ema10 = close / ema10 - 1
ema3_vs_ema10  = ema3  / ema10 - 1  # croisement rapide

# RSI 7 jours (pas RSI 14 — trop lent pour 3j)
rsi_7 = RSI(close, window=7)

# Volatilité très courte
vol_3d = log_returns.rolling(3).std()
vol_5d = log_returns.rolling(5).std()
```

#### E. Calendrier BRVM

```python
jour_semaine = date.dayofweek   # 0=lundi, 4=vendredi
jour_mois    = date.day
est_lundi    = (dayofweek == 0).astype(int)
est_vendredi = (dayofweek == 4).astype(int)
fin_mois     = (day >= 25).astype(int)
debut_mois   = (day <= 5).astype(int)
```

Sur la BRVM, les effets calendaires sont marqués : les institutionnels opèrent en début de semaine, les ajustements de fin de mois créent des pics de volume.

### 4.4 Hyperparamètres XGBoost

```python
XGB_PARAMS = dict(
    max_depth         = 3,     # arbres peu profonds : patterns simples et locaux
    learning_rate     = 0.05,  # apprentissage modéré
    n_estimators      = 300,   # 300 arbres suffisent sur horizon court
    subsample         = 0.80,  # 80% des données par arbre (régularisation)
    colsample_bytree  = 0.80,  # 80% des features par arbre
    min_child_weight  = 5,     # nœuds minimum 5 obs (évite surapprentissage)
    reg_alpha         = 0.05,  # L1 faible
    reg_lambda        = 1.0,   # L2 standard
    early_stopping_rounds = 30,
)
```

**Pourquoi `max_depth=3` ?**  
Les patterns microstructure sont **simples** : "si volume élevé ET prix en streak haussier → probabilité de continuation". Ces règles se capturent avec des arbres peu profonds. Un `max_depth=6` surapprendrait.

### 4.5 Walk-Forward Validation

```
Entraînement initial : 2000-01-01 → 2020-12-31
        │
        ├── Test Janvier 2021   (train < Jan 2021)
        ├── Test Février 2021   (train < Fév 2021)
        ├── Test Mars 2021      (train < Mars 2021)
        │   ...
        └── Test Décembre 2023  (train < Déc 2023)

Total : 36 fenêtres mensuelles
```

À chaque fenêtre, on **réentraîne** un modèle allégé (`n_estimators=200`) sur tout le passé disponible et on évalue sur le mois suivant. Le Spearman moyen sur ces 36 fenêtres est le vrai indicateur de performance.

### 4.6 Features Sélectionnées (top 15 par MI)

```
market_vol_20d     MI=0.9678  ← volatilité du marché (contexte)
market_rsi         MI=0.8559  ← RSI du marché BRVM
market_ret_5d      MI=0.7678  ← tendance marché 5j
market_ret_1d      MI=0.4843  ← rendement marché hier
jour_mois          MI=0.1489  ← effets calendaires
ret_3d             MI=0.0536  ← retour 3j
vol_5d             MI=0.0526  ← volatilité 5j
price_vs_ema3      MI=0.0522  ← position vs EMA 3j
ret_2d             MI=0.0517  ← retour 2j
ret_5d             MI=0.0474  ← retour 5j
gap_open           MI=...
ret_1d             MI=...
price_vs_ema5      MI=...
vol_3d             MI=...
jour_semaine       MI=...
```

> **Observation** : les features marché (market_vol_20d, market_rsi) dominent l'Information Mutuelle. Cela signifie que le **contexte marché** est crucial même sur 3 jours — une action ne se comporte pas pareil dans un marché calme vs un marché paniqué.

### 4.7 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.1316** |
| WF Spearman std | 0.054 |
| **% mois positifs** | **100% (36/36)** |
| WF Spearman min | 0.0231 |
| WF Spearman max | 0.2824 |
| Test Spearman | 0.0809 |
| Test AUC-ROC | 0.5614 |
| Test Accuracy | 53.9% |
| Test F1 | 0.529 |

**Palmarès au 9 avril 2026** : STAC #1, SCRC #2, NSBC #3

---

## 5. Modèle 1 Semaine — Microstructure

### 5.1 Différences vs le modèle 3j

Le modèle 1 semaine suit la **même philosophie microstructure** que le 3j, avec des ajustements pour l'horizon légèrement plus long :

| Paramètre | 3 Jours | 1 Semaine |
|-----------|---------|-----------|
| Target | `target_3j` | `target_7d` |
| BRVMTR rolling | 3j | 7j (min 4j) |
| Fenêtres prix | hi_3j, hi_5j | hi_5j, hi_10j |
| Retours | ret_1d→5d | ret_1d→7d |
| Volatilité | vol_3d, vol_5d | vol_3d, vol_5d, vol_7d |
| Volume trend | volume_trend_3j | volume_trend_3j + volume_trend_5j |
| RSI | rsi_7 | rsi_7 + rsi_10 |
| EMA | ema3, ema5, ema10 | ema3, ema5, ema10 + ema5_vs_ema10 |

### 5.2 Nouvelles features spécifiques 1sem

```python
# Volume trend sur 5j (plus pertinent pour 7j d'horizon)
volume_trend_5j = volume.rolling(5).mean() / volume.rolling(10).mean()

# Retour 7j (momentum propre à l'horizon)
ret_7d = close.pct_change(7)

# RSI 10j (exploitable quand on prédit à 7j)
rsi_10 = RSI(close, window=10)

# Volatilité 7j
vol_7d = log_returns.rolling(7).std()

# EMA supplémentaire
ema5_vs_ema10 = ema5 / ema10 - 1   # croisement ema5/ema10
```

### 5.3 Hyperparamètres XGBoost

Identiques au 3j — la complexité des patterns ne change pas significativement sur 7 jours.

```python
max_depth=3, learning_rate=0.05, n_estimators=300,
min_child_weight=5, reg_alpha=0.05, reg_lambda=1.0
```

### 5.4 Features Sélectionnées (top 15 par MI)

```
market_vol_20d     MI=0.4460
market_rsi         MI=0.3856
market_ret_5d      MI=0.3102
market_ret_1d      MI=0.1955
jour_mois          MI=0.0611
hl_ratio           MI=0.0605  ← amplitude bougie apparaît (nouveau vs 3j)
vol_7d             MI=0.0560  ← volatilité 7j (nouvelle feature)
body_ratio         MI=0.0552  ← corps de bougie (nouveau vs 3j)
vol_5d             MI=0.0530
rsi_10             MI=0.0484  ← RSI 10j (nouveau vs 3j)
ret_7d             MI=...
ret_5d             MI=...
ret_3d             MI=...
price_vs_ema5      MI=...
price_vs_ema3      MI=...
```

**Différence notable vs 3j** : `hl_ratio`, `body_ratio`, et `rsi_10` apparaissent dans le top 15 de la 1sem mais pas du 3j. Sur 7 jours, la structure de bougie et le RSI 10j deviennent informatifs.

### 5.5 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.1324** |
| WF Spearman std | 0.060 |
| **% mois positifs** | **97.2% (34/36)** |
| WF Spearman min | -0.0214 |
| WF Spearman max | 0.2331 |
| Test Spearman | 0.0256 |
| Test AUC-ROC | 0.5615 |
| Test Accuracy | 53.7% |
| Test F1 | 0.564 |

**Palmarès au 9 avril 2026** : NSBC #1, BOABF #2, ORGT #3

---

## 6. Modèle 1 Mois — Momentum Court

### 6.1 Philosophie

Sur 1 mois, on bascule vers un régime différent. Les effets microstructure s'estompent. On commence à capter des signaux de **momentum** (une action qui a monté ces 6-12 derniers mois a tendance à continuer) et de **valorisation relative** dans un contexte sectoriel.

Les fondamentaux annuels restent secondaires sur 1 mois, mais le positionnement de l'action vis-à-vis de ses moyennes historiques devient important.

### 6.2 Construction de la cible

```python
# Rendement forward 30 jours de trading
target_1m = target_future_variation_30d  # fourni par SGI

# BRVMTR forward 30 jours
mkt_fwd30 = mkt_daily.rolling(30, min_periods=15).sum()

alpha = target_1m - (exp(mkt_fwd30) - 1) * 100
```

### 6.3 Feature Engineering — Momentum + Technique

#### A. Position vis-à-vis des moyennes longues

```python
# SMA 200 jours (indisponible à 3j, crucial à 1m)
sma200 = close.rolling(200, min_periods=100).mean()
price_vs_sma200 = close / sma200 - 1   # au-dessus/dessous de la tendance longue

# EMA 20, 50, 100, 200
price_vs_ema20  = close / ema20  - 1
price_vs_ema50  = close / ema50  - 1
price_vs_ema100 = close / ema100 - 1
price_vs_ema200 = close / ema200 - 1
ema20_vs_ema200 = ema20 / ema200 - 1   # golden/death cross
```

#### B. Momentum multi-fenêtres

```python
for w in [20, 60, 90, 120, 180, 240, 360, 480, 720]:
    mom_Wd = close.pct_change(w)

# Ratios de momentum (continuation vs retour à la moyenne)
mom_12m_vs_1m  = mom_360d / (abs(mom_20d)  + 1e-9)
mom_24m_vs_6m  = mom_720d / (abs(mom_180d) + 1e-9)
mom_6m_vs_3m   = mom_180d / (abs(mom_90d)  + 1e-9)
mom_12m_vs_3m  = mom_360d / (abs(mom_90d)  + 1e-9)
```

#### C. Volatilité réalisée multi-fenêtres

```python
lr_1d = log(close / close.shift(1))

for w in [5, 10, 20, 60, 90, 120, 180, 240]:
    vol_Wd = lr_1d.rolling(w).std()

# Ratios de volatilité (expansion/contraction)
vol_ratio_5_20  = vol_5d  / vol_20d   # volatilité courte vs longue
vol_ratio_20_90 = vol_20d / vol_90d
```

#### D. RSI multi-fenêtres

```python
for w in [14, 28, 63, 126]:
    rsi_w = RSI(close, window=w)
```

#### E. Volume relatif

```python
vol_ratio_90d  = volume / volume.rolling(90).mean()
vol_ratio_180d = volume / volume.rolling(180).mean()
log_volume     = log(1 + volume)
```

#### F. Fondamentaux (secondaires à 1m)

```python
# Repris des données fondamentales (année Y-1)
annual_vol        # volatilité annuelle de l'action
annual_ret        # rendement annuel
annual_turnover   # volume annuel normalisé
market_cap_log    # capitalisation boursière log
hi52_ratio        # prix vs plus haut 52 semaines
lo52_ratio        # prix vs plus bas 52 semaines
valorisation_log  # valorisation relative log
```

### 6.4 Hyperparamètres XGBoost

```python
XGB_PARAMS = dict(
    max_depth         = 4,     # légèrement plus profond (interactions fondamentaux)
    learning_rate     = 0.015,
    n_estimators      = 800,
    subsample         = 0.75,
    colsample_bytree  = 0.75,
    min_child_weight  = 15,    # plus conservateur
    reg_alpha         = 0.10,
    reg_lambda        = 1.5,
    early_stopping_rounds = 50,
)
```

**Pourquoi `min_child_weight=15` ?** Sur 1 mois, on a moins d'observations par action que sur 3 jours. On régularise davantage pour éviter de surapprendresur des patterns rares.

### 6.5 Walk-Forward Validation

```
Split mensuel : 24 fenêtres (Jan 2021 → Déc 2022)
Pour chaque mois M :
  - Train : toutes données < M
  - Test  : mois M
```

### 6.6 Features Sélectionnées (top 20)

```
price_vs_sma200    ← position vs tendance longue
annual_vol         ← volatilité annuelle
annual_turnover    ← volume annuel normalisé
market_cap_log     ← taille de l'entreprise
annual_ret         ← rendement annuel
hi52_ratio         ← prix vs plus haut 52 semaines
lo52_ratio         ← prix vs plus bas 52 semaines
annual_vol_norm    ← vol normalisée
market_vol_20d     ← contexte marché
market_rsi         ← RSI marché
market_ret_20d     ← rendement marché 20j
market_zscore      ← z-score marché
market_ret_5d      ← rendement marché 5j
rsi_actuel         ← RSI 14j action
ret_1an            ← rendement 1 an
valorisation_log   ← valorisation
ret_3ans           ← rendement 3 ans
ret_1mois          ← rendement 1 mois
ret_5ans           ← rendement 5 ans
mom_12m_vs_1m      ← ratio momentum long/court
```

### 6.7 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.0761** |
| WF Spearman std | 0.128 |
| **% mois positifs** | **71% (17/24)** |
| Test Spearman | 0.003 |
| Test AUC-ROC | 0.526 |
| Test Accuracy | 52.3% |
| Test F1 | 0.604 |

---

## 7. Modèle 3 Mois — Momentum Moyen

### 7.1 Philosophie

Sur 3 mois, on entre dans le régime du **momentum classique** de la finance académique. Le momentum de Jegadeesh & Titman (1993) dit : "les actions qui ont surperformé les 12 derniers mois tendent à continuer sur les 3-6 mois suivants".

Sur la BRVM, ce signal est exploitable car :
- Peu d'investisseurs institutionnels font du momentum trading
- Les prix s'ajustent lentement aux nouvelles informations
- Les fondamentaux ont le temps de se refléter dans les prix

### 7.2 Construction de la cible

```python
# Rendement forward 90 jours
target_3m = target_future_variation_90d

# BRVMTR forward 90 jours
mkt_fwd90 = mkt_daily.rolling(90, min_periods=45).sum()

alpha = target_3m - (exp(mkt_fwd90) - 1) * 100
```

### 7.3 Features Clés Supplémentaires vs 1m

```python
# Momentum très long (plus important à 3m)
mom_240d   # momentum 1 an passé
mom_360d   # momentum
mom_720d   # momentum 3 ans

# Volatilité longue
vol_90d    # volatilité trimestrielle

# Ratios cross-horizon
mom_12m_vs_1m = mom_360d / (abs(mom_20d) + 1e-9)
```

### 7.4 Hyperparamètres XGBoost

```python
XGB_PARAMS = dict(
    max_depth         = 4,
    learning_rate     = 0.012,
    n_estimators      = 1000,
    subsample         = 0.75,
    colsample_bytree  = 0.75,
    min_child_weight  = 18,    # encore plus conservateur
    reg_alpha         = 0.10,
    reg_lambda        = 1.5,
    early_stopping_rounds = 50,
)
```

### 7.5 Walk-Forward Validation

```
Split trimestriel : 12 fenêtres (Q1 2021 → Q4 2023)
Pour chaque trimestre T :
  - Train : toutes données < T
  - Test  : trimestre T
```

### 7.6 Features Sélectionnées (top 20)

```
price_vs_sma200    ← position vs tendance longue (très importants à 3m)
annual_vol
annual_ret
market_cap_log
annual_turnover
hi52_ratio
lo52_ratio
annual_vol_norm
ret_3ans
ret_5ans
rsi_actuel
ret_1an
ret_1mois
valorisation_log
beta_1an           ← beta (sensibilité au marché) — nouveau à 3m
mom_12m_vs_1m
ret_1sem
mom_360d           ← momentum 12 mois — nouveau à 3m
vol_90d            ← volatilité trimestrielle — nouveau à 3m
mom_240d           ← momentum 8 mois — nouveau à 3m
```

### 7.7 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.0869** |
| WF Spearman std | 0.121 |
| **% trimestres positifs** | **67% (8/12)** |
| Test Spearman | 0.051 |
| Test AUC-ROC | 0.525 |
| Test Accuracy | 53.9% |
| Test F1 | 0.624 |

**Palmarès :** SVOC #1, PALC #2, PRSC #3

---

## 8. Modèle 6 Mois — Fondamental + Tendance

### 8.1 Philosophie

Sur 6 mois, les **fondamentaux commencent à dominer**. La valorisation relative (une action bon marché par rapport à ses pairs) tend à se corriger sur ce délai. Le momentum long terme (performance sur 2-3 ans) est également très informatif.

C'est l'horizon le plus difficile car :
- Trop long pour que la microstructure aide
- Trop court pour que les fondamentaux annuels dominent pleinement
- Les périodes de 6 mois capturent souvent soit une hausse soit une baisse de cycle entier

### 8.2 Construction de la cible

```python
# Rendement forward 180 jours
target_6m = target_future_variation_180d

# BRVMTR forward 180 jours
mkt_fwd180 = mkt_daily.rolling(180, min_periods=90).sum()

alpha = target_6m - (exp(mkt_fwd180) - 1) * 100
```

### 8.3 Features Clés Spécifiques 6m

```python
# Momentum très long — dominant à 6m
mom_720d       # rendement 2 ans
mom_480d       # rendement 18 mois

# Ratios momentum long terme
mom_24m_vs_6m  = mom_720d / (abs(mom_180d) + 1e-9)

# Volatilité longue
vol_180d       # volatilité semestrielle

# Interaction momentum × volatilité (signal composite)
mom360_x_vol180 = mom_360d * vol_180d
mom180_x_vol90  = mom_180d * vol_90d
```

### 8.4 Pourquoi la variance est élevée (std=0.225)

La variance très élevée du walk-forward (0.225 contre 0.054 pour le 3j) s'explique par les événements exceptionnels capturés dans les 6 fenêtres semestrielles :

| Semestre | Événement | Impact Spearman |
|---------|-----------|----------------|
| S1 2021 | Recovery post-COVID irrégulière | Variable |
| S2 2021 | Retour à la normale | Positif |
| S1 2022 | Début bear market global | Négatif |
| S2 2022 | Rebond | Positif |
| S1 2023 | Stabilisation | Positif |
| S2 2023 | Hausse BRVM | Positif |

Avec seulement 6 fenêtres, chaque événement pèse 17% de la moyenne — d'où la volatilité.

### 8.5 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.1085** |
| WF Spearman std | **0.225** (élevée, voir explication) |
| **% semestres positifs** | **67% (4/6)** |
| Test Spearman | 0.010 |
| Test AUC-ROC | 0.534 |
| Test Accuracy | 53.6% |
| Test F1 | 0.616 |

---

## 9. Modèle 12 Mois — Fondamental Long Terme

### 9.1 Philosophie

Sur 12 mois, on est dans le régime **fondamental pur**. Les signaux microstructure sont du bruit total. Ce qui compte :
- **Solidité financière** : une entreprise avec de bons fondamentaux surperformera sur 1 an
- **Valorisation** : une action sous-valorisée par rapport à ses pairs tendra à se corriger
- **Momentum 2-3 ans** : la tendance longue est prédictive de la tendance future
- **Taille** : sur la BRVM, les petites capitalisations ont tendance à surperformer

C'est le modèle le plus performant (WF Spearman=0.2489) car le signal/bruit est meilleur sur 1 an.

### 9.2 Construction de la cible

```python
# Rendement forward 365 jours
target_12m = target_future_variation_365d

# BRVMTR forward 365 jours
mkt_fwd365 = mkt_daily.rolling(365, min_periods=180).sum()

alpha = target_12m - (exp(mkt_fwd365) - 1) * 100
```

### 9.3 Walk-Forward Validation

```
Split annuel : 4 fenêtres (années 2021, 2022, 2023, 2024)

  Année 2021 : train sur 2000-2020 → test 2021
  Année 2022 : train sur 2000-2021 → test 2022
  Année 2023 : train sur 2000-2022 → test 2023
  Année 2024 : train sur 2000-2023 → test 2024
```

> **Limitation** : 4 fenêtres seulement. C'est peu pour être statistiquement robuste. Mais c'est la contrainte inhérente à l'horizon 12 mois — on ne peut pas avoir plus de fenêtres annuelles sans données futures.

### 9.4 Features Sélectionnées (top 20)

```
market_cap_log     ← taille entreprise (petites cap surperforment BRVM)
annual_vol         ← volatilité annuelle
annual_ret         ← rendement annuel historique
annual_turnover    ← liquidité historique
lo52_ratio         ← prix vs plus bas 52 semaines (value signal)
hi52_ratio         ← prix vs plus haut 52 semaines
annual_vol_norm    ← vol normalisée
rsi_actuel         ← RSI 14j
ret_3ans           ← momentum 3 ans
ret_5ans           ← momentum 5 ans
valorisation_log   ← valorisation relative
ret_1an            ← momentum 1 an (Jegadeesh-Titman)
ret_1mois          ← momentum 1 mois
ret_1sem           ← momentum 1 semaine
beta_1an           ← sensibilité marché
vol_240d           ← volatilité 240j
mom_720d           ← momentum 24 mois
mom_24m_vs_12m     ← accélération momentum long terme
vol_180d           ← volatilité 6 mois
mom_480d           ← momentum 18 mois
```

**Absent** : toutes les features microstructure (volume_spike, streak, gap_open, hl_ratio court terme) — elles n'apportent aucun signal sur 12 mois.

### 9.5 Résultats

| Métrique | Valeur |
|----------|--------|
| **WF Spearman moyen** | **0.2489** ← meilleur de tous |
| WF Spearman std | **0.074** ← le plus stable |
| **% années positives** | **100% (4/4)** |
| Test Spearman | **0.182** ← meilleur test set |
| Test AUC-ROC | **0.595** ← meilleur AUC |
| Test Accuracy | 53.8% |
| Test F1 | 0.622 |

**Palmarès :** SVOC #1 (score=1.000), SNTS #2, TTLS #3, SGBC #4

---

## 10. Comparaison des Approches

### 10.1 Philosophie par horizon

| Horizon | Régime | Features dominantes | Signal clé |
|---------|--------|--------------------|-|
| 3j | Microstructure | Volume, streak, EMA 3j | Inertie de prix BRVM |
| 1sem | Microstructure+ | Volume, bougie, RSI 10j | Continuation court terme |
| 1m | Momentum court | SMA200, RSI 14j, mom 12m | Position vs tendance |
| 3m | Momentum moyen | Mom 12m, vol 90j, beta | Momentum Jegadeesh-Titman |
| 6m | Fondamental+ | Mom 24m, vol 180j, interactions | Valorisation + tendance |
| 12m | Fondamental pur | Market cap, mom 3-5ans, beta | Qualité fondamentale |

### 10.2 Features exclues intentionnellement

| Feature | Exclue de | Raison |
|---------|-----------|--------|
| SMA 200 | 3j, 1sem | Inutile sur horizon < 2 semaines |
| PER, dividende | 3j, 1sem, 1m | Irrélevant sur < 1 mois |
| RSI 14j | 3j | Trop lent pour 3 jours |
| Volume spike | 6m, 12m | Bruit pur sur 6-12 mois |
| Streak | 6m, 12m | Signal de 3-5 jours max |
| Fondamentaux annuels Y | Tous | Lookahead bias — on utilise Y-1 |

### 10.3 Évolution de la profondeur XGBoost

```
Horizon   max_depth   Explication
────────  ─────────   ─────────────────────────────────────────
3j             3      Patterns simples → arbres peu profonds
1sem           3      Idem
1m             4      Interactions fondamentaux commence
3m             4      Idem
6m             4      Idem
12m            4      Fondamentaux complexes mais régularisés
```

### 10.4 Évolution de la régularisation

```
Horizon   min_child_weight   n_estimators   Explication
────────  ────────────────   ────────────   ─────────────────────
3j                  5             300       Beaucoup d'obs, peu régularisé
1sem                5             300       Idem
1m                 15             800       Moins d'obs par action/mois
3m                 18            1000       Encore moins d'obs
6m                 18            1000       Idem
12m                18            1000       Idem
```

---

## 11. Résultats et Métriques Finales

### 11.1 Walk-Forward (indicateur principal de qualité)

| Horizon | WF Spearman | Std | % Positifs | N Splits |
|---------|-------------|-----|------------|---------|
| 3j      | 0.1316      | 0.054 | **100%** | 36 mois |
| 1sem    | 0.1324      | 0.060 | **97%** | 36 mois |
| 1m      | 0.0761      | 0.128 | 71% | 24 mois |
| 3m      | 0.0869      | 0.121 | 67% | 12 trim |
| 6m      | 0.1085      | 0.225 | 67% | 6 sem |
| **12m** | **0.2489**  | **0.074** | **100%** | 4 ans |

### 11.2 Test Set 2021-2026

| Horizon | Spearman | AUC-ROC | Accuracy | F1 |
|---------|----------|---------|----------|----|
| 3j      | 0.081    | 0.561   | 53.9%    | 0.529 |
| 1sem    | 0.026    | 0.562   | 53.7%    | 0.564 |
| 1m      | 0.003    | 0.526   | 52.3%    | 0.604 |
| 3m      | 0.051    | 0.525   | 53.9%    | 0.624 |
| 6m      | 0.010    | 0.534   | 53.6%    | 0.616 |
| **12m** | **0.182**| **0.595**| 53.8%   | 0.622 |

### 11.3 Interprétation des métriques

**Spearman Walk-Forward** (le plus important)
- Mesure la capacité du modèle à **ordonner les actions** par performance future
- `0.0` = aléatoire, `1.0` = parfait
- En finance académique, un Spearman > 0.05 sur données OOS est considéré significatif
- Notre 12m à 0.2489 est **excellent** pour un marché émergent

**% Périodes Positives**
- Sur combien de périodes de test le modèle a-t-il eu un Spearman > 0
- `100%` sur 3j et 12m = signal robuste et non dépendant d'une période exceptionnelle

**AUC-ROC**
- Probabilité que le modèle classe correctement une paire (bon/mauvais) aléatoire
- `0.5` = aléatoire, `1.0` = parfait
- Nos modèles entre 0.525 et 0.595 sont tous meilleurs que le hasard

**Accuracy 53-54%**
- Le modèle prédit correctement la direction (hausse vs baisse relative) dans 53-54% des cas
- Semble modeste, mais en finance, 53% sur 5 ans est **très difficile à atteindre**
- En trading, 53% de bonnes décisions avec un bon money management est profitable

---

## 12. Limites et Précautions

### 12.1 Ce que les métriques ne capturent pas

- **Coûts de transaction** : les ~1.5% de frais aller-retour sur BRVM ne sont pas modélisés
- **Slippage** : sur un marché peu liquide, acheter en taille déplace le prix
- **Concentration** : le palmarès suggère des actions, mais ne dit pas quelle taille prendre
- **Drawdown** : on ne sait pas quelle perte maximale on encourrait sur un portefeuille réel

### 12.2 Limites des données

- **Historique court pour 12m** : seulement 4 fenêtres de test annuelles
- **Fondamentaux incomplets** : certaines entreprises BRVM publient peu d'informations
- **Données OHLCV** : la cotation unique journalière de la BRVM limite la précision des features intraday

### 12.3 Risque de surapprentissage

Toutes les précautions ont été prises, mais le risque zéro n'existe pas :
- Features sélectionnées sur train uniquement (pas de data snooping)
- Walk-forward strict (jamais de données futures dans le train)
- Régularisation forte sur les horizons longs
- Mais : 47 actions = peu d'observations par modèle

### 12.4 Recommandation d'usage

```
USAGE RECOMMANDÉ → Aide à la décision, pas trading automatique

✅ Utiliser comme un filtre : "parmi les 47 actions, lesquelles 
   méritent d'être analysées en priorité cette semaine ?"

✅ Combiner avec analyse fondamentale :
   Si modèle ET analyse fondamentale sont alignés → signal fort

❌ Ne pas utiliser seul pour allouer du capital sans backtest 
   de portefeuille complet avec frais et slippage

❌ Ne pas utiliser sans comprendre le contexte marché :
   un signal 3j dans un krach boursier global reste risqué
```

---

## 13. Sources des Données et Approche de Modélisation

### D'où viennent les datasets ?

#### Source 1 — SGI (Société de Gestion et d'Intermédiation)

Les fichiers `dataset_sgi_*.csv` viennent de l'**API officielle de la BRVM** via la SGI.

```
SGI API  →  dataset_sgi_30d_*.csv    (152 832 lignes, 1998→2026)
             dataset_sgi_90d_*.csv   (150 906 lignes, 1998→2026)
             dataset_sgi_180d_*.csv  (148 040 lignes, 1998→2026)
             dataset_sgi_365d_*.csv  (142 371 lignes, 1998→2026)
```

**Colonnes fournies** : `symbol, date, close_price, volume, past_variation_7d, target_future_variation_Nd`

> La colonne `target_future_variation_Nd` est déjà calculée par la SGI — c'est le rendement forward réel de l'action sur N jours.

#### Source 2 — GitHub Actions (OHLCV quotidien)

Le fichier `dataset_enrichi_1m_latest.csv` est généré par `prepare_data_1m.py` qui scrape les données OHLCV (Open/High/Low/Close/Volume) de la BRVM quotidiennement via GitHub Actions.

```
BRVM website / API  →  prepare_data_1m.py  →  dataset_enrichi_1m_latest.csv
                                               (151 249 lignes, 2000→2026)
```

**Colonnes** : `open, high, low, close_price, volume` + indicateurs calculés (`market_ret_1d`, `hl_ratio`, `market_rsi`...)

#### Source 3 — Fondamentaux (saisis manuellement)

```
fundamentals_brvm.csv      → 48 actions × 15 colonnes (statiques, dernière valeur connue)
hist_fundamentals_brvm.csv → 979 lignes = historique par année par action
```

**Colonnes** : `beta_1an, rsi_actuel, ret_1an, ret_3ans, ret_5ans, pe_ratio, roe_pct, ...`

#### Datasets 3j et 7d (générés par nous)

Ils **n'existaient pas** dans la SGI. On les a calculés directement depuis `dataset_enrichi_1m_latest.csv` :

```python
# Rendement forward 3 jours de trading
fwd = close_price.shift(-3) / close_price - 1
```

---

### Régression ou Classification ? Les deux en parallèle

Pour chaque horizon, on entraîne **deux modèles XGBoost simultanément** :

#### Modèle 1 — XGBRegressor (Régression)

```python
# Cible : rang percentile [0.0 → 1.0]
y_reg = rank(alpha, par_date)  # ex: 0.91 = top 9% ce jour-là

reg = XGBRegressor(objective='reg:squarederror')
reg.fit(X_train, y_reg)

# Sortie : score de surperformance estimée
pred_alpha = reg.predict(X)   # ex: 0.78
```

**Ce qu'il apprend** : "quelle position dans le classement cette action va-t-elle occuper ?"

#### Modèle 2 — XGBClassifier (Classification)

```python
# Cible : 1 si l'action surperforme le médian, 0 sinon
y_clf = (rank > 0.5).astype(int)  # 1 = top 50%, 0 = bottom 50%

clf = XGBClassifier(objective='binary:logistic')
clf.fit(X_train, y_clf)

# Sortie : probabilité de surperformer le médian
prob_hausse = clf.predict_proba(X)[:, 1]  # ex: 0.67 = 67% de chance
```

**Ce qu'il apprend** : "est-ce que cette action va battre au moins la moitié des autres ?"

#### Fusion des deux scores (score final)

```python
score = rank(pred_alpha) * 0.60   # 60% régression
      + rank(prob_hausse) * 0.40  # 40% classification
```

| | Régression | Classification |
|---|---|---|
| **Ce qu'on prédit** | Rang estimé [0→1] | Probabilité de surperformer |
| **Avantage** | Ordonne finement les actions | Robuste aux outliers |
| **Poids dans le score final** | 60% | 40% |

**Pourquoi les deux ?** La régression est plus précise mais sensible aux valeurs extrêmes. La classification est plus robuste. En combinant les deux, on obtient un signal plus stable.

---

*Document généré le 9 avril 2026*  
*Modèles entraînés le 9 avril 2026 (3j, 1sem) et 6 avril 2026 (1m, 3m, 6m, 12m)*  
*Version API : 3.0 — 6 horizons actifs*
