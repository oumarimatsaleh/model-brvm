"""
update_fundamentals.py
======================
Télécharge les indicator.csv depuis GitHub (Fredysessie/brvm-data-public)
pour toutes les actions BRVM et construit data/fundamentals_brvm.csv
avec les features fondamentales proxy suivantes :

  beta_1an       — bêta 1 an vs marché (risque systématique)
  rsi_actuel     — RSI actuel (momentum technique)
  ret_1an        — variation 1 an (%) – momentum long terme
  ret_3ans       — variation 3 ans (%) – performance long terme
  ret_5ans       — variation 5 ans (%) – performance très long terme
  valorisation   — capitalisation boursière normalisée (log10)
  ret_1mois      — variation 1 mois (%) – momentum court terme

Ces features seront chargées par run_brvm_1m.py (section 2 – Fondamentaux).
Comme elles sont statiques (snapshot), la MI les comparera aux features
dynamiques ; leur utilité marginale dépend de la stabilité du signal.

Lancement :
  python update_fundamentals.py

Prérequis :
  - pip install requests pandas
  - Connexion internet
"""

import sys, time, warnings
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
API_BASE = "https://api.github.com/repos/Fredysessie/brvm-data-public/contents/data"
RAW_BASE = "https://raw.githubusercontent.com/Fredysessie/brvm-data-public/main/data"
DATA_DIR = Path('data')
DATA_DIR.mkdir(exist_ok=True)
OUT_PATH = DATA_DIR / 'fundamentals_brvm.csv'
DELAY    = 0.4   # secondes entre requêtes GitHub

# Actions à exclure (indices, pas des actions individuelles)
INDICES_PREFIX = [
    'BRVM-', 'BRVM30', 'BRVMAG', 'BRVMAS', 'BRVMC',
    'BRVMDI', 'BRVMFI', 'BRVMIN', 'BRVMPA', 'BRVMPR',
    'BRVMSP', 'BRVMTR', 'currency_data',
]

# ─────────────────────────────────────────────────────────────
# ÉTAPE 1 — Récupérer la liste des tickers
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. LISTE DES TICKERS (GitHub)")
print("=" * 60)

def get_action_tickers():
    try:
        r = requests.get(API_BASE, headers={"User-Agent": "BRVM-ML"}, timeout=20)
        r.raise_for_status()
        items = r.json()
        tickers = [
            i['name'] for i in items
            if i['type'] == 'dir'
            and not any(i['name'].startswith(p) for p in INDICES_PREFIX)
        ]
        return sorted(tickers)
    except Exception as e:
        print(f"  ERREUR : {e}")
        return []

tickers = get_action_tickers()
print(f"  Tickers trouvés : {len(tickers)}")
print(f"  {tickers[:10]} ... {tickers[-5:]}")

# ─────────────────────────────────────────────────────────────
# ÉTAPE 2 — Télécharger les indicator.csv
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. TELECHARGEMENT INDICATOR.CSV")
print("=" * 60)

def parse_valorisation(val):
    """
    Convertit Valorisation en valeur numérique (XOF).
    Formats observés : "1.064e+12", "308 264 M", "5.4 B", "NaN"
    Retourne None si non parseable.
    """
    if pd.isna(val):
        return None
    s = str(val).strip().replace('\xa0', ' ')
    # Déjà un nombre scientifique ou entier
    try:
        return float(s)
    except ValueError:
        pass
    # Formats avec suffixe
    s_upper = s.upper()
    multiplier = 1.0
    for suffix, mult in [('T', 1e12), ('B', 1e9), ('G', 1e9), ('M', 1e6), ('K', 1e3)]:
        if suffix in s_upper:
            s_clean = s_upper.replace(suffix, '').replace(' ', '').replace(',', '.')
            try:
                return float(s_clean) * mult
            except ValueError:
                pass
    # Tenter de retirer espaces et virgules
    s_clean = s.replace(' ', '').replace(',', '.')
    try:
        return float(s_clean)
    except ValueError:
        return None

def to_float(val):
    """Convertit val en float, retourne None si impossible."""
    if pd.isna(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        # Essayer en remplaçant virgule par point
        try:
            return float(str(val).replace(',', '.').replace(' ', ''))
        except ValueError:
            return None

def download_indicator(ticker):
    """
    Télécharge {ticker}.indicator.csv pour un ticker.
    Retourne un dict avec les features extraites, ou None.

    Colonnes observées dans le repo GitHub :
      Beta_1_An, RSI, Valorisation,
      1_Semaine_Variation, 1_Mois_Variation,
      1_An_Variation, 3_Ans_Variation, 5_Ans_Variation
    Note: les variations sont en décimal (0.562 = +56.2%)
    """
    url = f"{RAW_BASE}/{ticker}/{ticker}.indicator.csv"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        if df.empty:
            return None

        df.columns = [c.strip() for c in df.columns]
        row = df.iloc[0]

        result = {'symbol': ticker}

        # Beta 1 An (risque systématique)
        if 'Beta_1_An' in df.columns:
            result['beta_1an'] = to_float(row['Beta_1_An'])

        # RSI actuel (momentum technique)
        if 'RSI' in df.columns:
            result['rsi_actuel'] = to_float(row['RSI'])

        # Variation 1 semaine (décimal)
        if '1_Semaine_Variation' in df.columns:
            result['ret_1sem'] = to_float(row['1_Semaine_Variation'])

        # Variation 1 mois (décimal)
        if '1_Mois_Variation' in df.columns:
            result['ret_1mois'] = to_float(row['1_Mois_Variation'])

        # Variation 1 an (décimal)
        if '1_An_Variation' in df.columns:
            result['ret_1an'] = to_float(row['1_An_Variation'])

        # Variation 3 ans (décimal)
        if '3_Ans_Variation' in df.columns:
            result['ret_3ans'] = to_float(row['3_Ans_Variation'])

        # Variation 5 ans (décimal)
        if '5_Ans_Variation' in df.columns:
            result['ret_5ans'] = to_float(row['5_Ans_Variation'])

        # Valorisation → log10(market_cap en XOF)
        if 'Valorisation' in df.columns:
            raw_val = parse_valorisation(row['Valorisation'])
            if raw_val is not None and raw_val > 0:
                result['valorisation_log'] = round(np.log10(raw_val), 4)

        return result if len(result) > 1 else None

    except Exception as e:
        print(f"    ERREUR {ticker}: {e}")
        return None

# Télécharger pour tous les tickers
raw_results = []
ok, skip, err = 0, 0, 0

for i, ticker in enumerate(tickers, 1):
    print(f"  [{i:02d}/{len(tickers)}] {ticker:<10}", end=' ')
    data = download_indicator(ticker)
    if data is not None:
        raw_results.append(data)
        # Afficher les features trouvées
        keys = [k for k in data if k != 'symbol' and data[k] is not None]
        print(f"OK  → {keys}")
        ok += 1
    else:
        print("non disponible")
        skip += 1
    time.sleep(DELAY)

print(f"\n  OK: {ok} | Skipped: {skip} | Total: {len(tickers)}")

# ─────────────────────────────────────────────────────────────
# ÉTAPE 3 — Construire le DataFrame final
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. CONSTRUCTION DU CSV")
print("=" * 60)

if not raw_results:
    print("  ERREUR : Aucune donnée téléchargée. Vérifiez la connexion.")
    sys.exit(1)

df_new = pd.DataFrame(raw_results)
df_new = df_new.sort_values('symbol').reset_index(drop=True)

# ── Colonnes disponibles ──────────────────────────────────────
feature_cols = [c for c in df_new.columns if c != 'symbol']
print(f"  Tickers : {len(df_new)}")
print(f"  Features extraites : {feature_cols}")

# Taux de couverture par colonne
for col in feature_cols:
    if col in df_new.columns:
        n_ok = df_new[col].notna().sum()
        print(f"    {col:<25} : {n_ok}/{len(df_new)} ({n_ok/len(df_new)*100:.0f}%)")

# ── Fusionner avec les données PE/PB existantes ──────────────
# On garde les colonnes originales si le fichier existait déjà
if OUT_PATH.exists():
    df_old = pd.read_csv(OUT_PATH)
    old_extra_cols = [c for c in df_old.columns if c not in ('symbol',) + tuple(feature_cols)]
    if old_extra_cols:
        print(f"\n  Fusion avec colonnes existantes : {old_extra_cols}")
        df_new = df_new.merge(df_old[['symbol'] + old_extra_cols], on='symbol', how='left')

# Remplir les NaN par médiane (pour les rares valeurs manquantes)
for col in feature_cols:
    if col in df_new.columns:
        med = df_new[col].median()
        n_filled = df_new[col].isna().sum()
        if n_filled > 0:
            df_new[col] = df_new[col].fillna(med)
            print(f"  {col} : {n_filled} NaN remplis par médiane ({med:.4f})")

# ─────────────────────────────────────────────────────────────
# ÉTAPE 4 — Sauvegarde
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. SAUVEGARDE")
print("=" * 60)

df_new.to_csv(OUT_PATH, index=False)
print(f"  Fichier : {OUT_PATH}")
print(f"  Tickers : {len(df_new)}")
print(f"  Colonnes : {df_new.columns.tolist()}")

print("\n  Aperçu :")
print(df_new.head(8).to_string(index=False))

print(f"""
RESUME
------
  Fichier sauvegarde : {OUT_PATH}
  {len(df_new)} actions, {len(df_new.columns)-1} features

  Prochaine etape :
    python run_brvm_1m.py
  (les features fondamentales seront automatiquement intégrées
   par la sélection par Information Mutuelle)
""")
