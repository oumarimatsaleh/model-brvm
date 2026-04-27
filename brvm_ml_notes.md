# Modèle prédictif de machine learning

Créer un modèle prédictif de machine learning pour prédire le palmarès futur en filtrant des dates.



---

## 1. Clarifier ton objectif

# Types de modèles pour prédire un palmarès

## Modèle de régression
**Question :**  
"Quel est le rang probable de cette action parmi toutes les autres ?"

**Sortie :**
- pred_alpha
- score_alpha

---

## Modèle de classification
**Question :**  
"Est-ce que cette action a plus de chances de monter ou de baisser ?"

**Sortie :**
- prob_hausse
- signal

---

## Palmarès (combinaison des modèles)
Combine les deux approches pour répondre à la question :

**"Quelles sont les 10 meilleures actions à surveiller aujourd'hui ?"**

 
---

## 2. Collecte des données (BRVM)


# Détails des données et features du modèle BRVM

---

## 1. Prix OHLCV 

| Lettre | Signification | Exemple BOAN |
|--------|--------------|--------------|
| O — Open | Prix à l'ouverture de la séance | 3 100 FCFA |
| H — High | Prix le plus haut de la séance | 3 200 FCFA |
| L — Low | Prix le plus bas de la séance | 3 050 FCFA |
| C — Close | Prix à la clôture | 3 150 FCFA |
| V — Volume | Nombre d'actions échangées | 1 250 titres |

✅ **Implémenté** — chargé depuis `dataset_enrichi_1m_latest.csv`, utilisé dans toute la pipeline.

---

## 2. Fondamentaux annuels

Les fondamentaux annuels, c’est simplement les informations financières importantes d’une entreprise sur une année entière.

| Variable | Ce que ça mesure |
|----------|----------------|
| Beta | Sensibilité de l'action vs le marché BRVM |
| RSI actuel | Niveau de surachat/survente sur 1 an |
| Market Cap | Taille de la société (log) |
| Volatilité annuelle | Risque historique sur 1 an |
| Ret 1an / 3ans / 5ans | Performance passée long terme |
| Hi52 / Lo52 ratio | Position vs plus haut/bas 52 semaines |

✅ **Implémenté** — chargés depuis `fundamentals_brvm.csv` et `hist_fundamentals_brvm.csv`, mergés dans `load_raw_data()`.

---

## 3. Règles spécifiques BRVM

| Règle | Ce qu'on a fait |
|------|----------------|
| Limit Up/Down ±7.5% | `limit_up_streak`, `limit_down_streak`, `post_limit_up_1d` |
| Suspension | `suspension_flag`, `suspension_streak`, `post_suspension` |
✅ **Implémenté** — dans `brvm_features.py`, appliqué à tous les 6 modèles après réentraînement.

---

## 4. Indicateurs techniques calculés

## Ce sont des features mathématiques calculées à partir des prix et volumes historiques. Contrairement aux fondamentaux (données annuelles), ils changent chaque jour et capturent la dynamique récente du titre.

| Indicateur | Formule simplifiée | Implémenté |
|------------|------------------|------------|
| RSI | Mesure si l'action est survendue ou surachetée.
| EMA | Mesure la tendance, donne plus de poids aux prix récents.
| Momentum |Mesure la vitesse de variation du prix sur N jours.j | ✅ |
| Z-Score | Écart du prix vs sa moyenne / écart-type 60/120j | ✅ |
| Volatilité | Écart-type des rendements sur 3→240j | ✅ |
| Streak | Nb de jours consécutifs en hausse/baisse | ✅ |
| Volume Spike | Volume du jour / moyenne 5/10/20j | ✅ |
| Bollinger Bands | %B et largeur des bandes | ✅ (1m/3m/6m/12m) |
| MACD | Croisement EMA 12/26j | ✅ (1m/3m/6m/12m) |
| ATR | Average True Range (volatilité réelle H-L-C) | ✅ (1m/3m/6m/12m) |

---
 

### 7.4 Marché ouvert lundi → vendredi

Attention au **gap week-end** (entre vendredi et lundi).

**Feature utile :**

```python
delta_jours = (date - date_precedente).days
# Si > 1 → effet week-end
```

---

 

## 8. Prix des Matières Premières

### Idée générale

Les entreprises cotées sur la BRVM dépendent beaucoup des matières premières.

> Prix d'une matière première aujourd'hui → impact sur les entreprises **plus tard**.

**Exemple : cacao → PALC**

| Étape | Ce qui se passe |
|-------|----------------|
| Aujourd'hui | Cacao : 1000 → 1300 (+30%) |
| Dans 1–3 mois | Production, récolte, exportation, contrats |
| Dans 3 mois | PALC vend plus cher → CA ↑ |

**❌ Mauvais modèle :**
```
prix cacao aujourd'hui → impact aujourd'hui
```

**✅ Bon modèle :**
```
prix cacao aujourd'hui → impact PALC dans 3 mois
```

### Pourquoi c'est puissant pour ton ML

Tu ajoutes :
1. **Information externe (macro) :** cacao, coton, pétrole, palm oil
2. **Effet retardé :** 1 mois, 3 mois, 6 mois, 12 mois

**Tableau multi-entreprises :**

| Matière | Entreprise | Impact |
|---------|-----------|--------|
| Cacao | PALC | + revenus |
| Palm oil | SIVC | + marges |
| Coton | PRSC | + production |
| Uranium | SNTS | dépend export |

 
---

## 11. Données Démographiques / Géographiques

 

## 6. Évaluation

Ne regarde pas juste l'accuracy :

- 📊 **Pour rendement :** MSE, MAE
- 🏆 **Pour classement :** Precision@K (top 5 / top 10), Rank correlation (Spearman)
- 💰 **Simulation :** Backtesting (très important !)

---

# Performance des 6 modèles (Walk-Forward Spearman)

| Modèle | WF Spearman| AUC-ROC |
|--------|------------|---------|
| 3j     | 0.1337     | 0.565   |
| 1sem   | 0.1372     | 0.566   |
| 1m     | 0.0707     | 0.518   |
| 3m     | 0.0899     | 0.529   |
| 6m     | 0.1168     | 0.525   |
| 12m    | 0.2361     | 0.602   |

---

## Backtests réels effectués

| Test | Période | Précision |
|------|--------|----------|
| 16/04/2024 → 22/04/2024 | 3j   | 44% |
| 03/04/2026 → 17/04/2026 | 1sem | 60% |

---

## Interprétation

- **WF Spearman > 0.10** = signal statistiquement significatif  
- **Modèle 12m** est le plus performant (**0.2361**)  
  → Les fondamentaux long terme sont plus prédictibles  
- **3j et 1sem** sont solides pour le trading court terme sur la BRVM  
- **50% = aléatoire**  
  → Les modèles dépassent ce seuil en moyenne  

---

 

## Conclusion

Les nouvelles features ont :

- Renforcé la **capacité de prédiction long terme**
- Maintenu une **bonne performance en court terme**
- Amélioré la **robustesse globale des modèles**

👉 Le modèle **12m** ressort comme le plus fiable pour des stratégies fondamentales  
👉 Les modèles **3j et 1sem** restent pertinents pour des approches tactiques court terme

-----------------
# Interprétation des outputs modèles (BRVM)

## prob_hausse — Probabilité de hausse

Modèle de **classification (XGBoost)**.

> "Quelle est la probabilité que l'action monte sur cet horizon ?"

- **72.5** → 72.5 % de chance de hausse  
- **38.0** → 38 % de chance de hausse (donc 62 % de baisse)  

**Plage : 0 à 100**

---

## score_alpha — Score alpha (surperformance relative)

Modèle de **régression (XGBoost)**.

Mesure la **surperformance attendue par rapport au marché**, pas un rendement.

**Formule :**score_alpha = (pred_alpha − 0.5) × 200

- **+60** → devrait surperformer ~80 % du marché  
- **−40** → devrait sous-performer ~70 % du marché  
- **0** → performance proche de la moyenne  

**Plage : −100 à +100**

⚠️ Ce n’est **pas un % de rendement**, mais un **classement relatif**.

---

## signal — Signal directionnel

Dérivé de **prob_hausse** :

| Signal | Condition | Interprétation |
|--------|----------|---------------|
| HAUSSE | prob ≥ 53 % | Biais haussier |
| BAISSE | prob ≤ 47 % | Biais baissier |
| NEUTRE | 47 % < prob < 53 % | Incertitude |

---

 