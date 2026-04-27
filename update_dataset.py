"""
update_dataset.py — Pipeline de synchronisation automatique BRVM
================================================================
Lance ce script chaque soir après la clôture (18h00) pour combler
le gap entre le dataset (arrêté au 03/04/2026) et aujourd'hui.

Usage :
    python update_dataset.py

Résultat :
    Ajoute la ligne du jour dans data/live_updates.csv
    Le dashboard utilisera automatiquement ces données accumulées.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import requests
import urllib3
urllib3.disable_warnings()
from pathlib import Path
from datetime import datetime, date
from bs4 import BeautifulSoup

DATA_DIR     = Path('data')
DATASET_FILE = DATA_DIR / 'dataset_enrichi_1m_latest.csv'
LIVE_FILE    = DATA_DIR / 'live_updates.csv'
BRVM_LIMIT   = 7.4   # seuil Limit Up / Limit Down BRVM (±7.5%)


# ─── 1. Scraping BRVM ────────────────────────────────────────────
def scrape_brvm_today():
    print("Scraping brvm.org...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    r = requests.get(
        'https://www.brvm.org/fr/cours-actions/0',
        headers=headers, timeout=20, verify=False
    )
    soup   = BeautifulSoup(r.text, 'html.parser')
    tables = soup.find_all('table')
    rows   = tables[3].find_all('tr')[1:]

    data = []
    for row in rows:
        cols = [td.get_text(strip=True) for td in row.find_all('td')]
        if len(cols) >= 7:
            try:
                data.append({
                    'symbol':      cols[0].strip(),
                    'close_price': float(cols[5].replace(' ', '').replace('\xa0', '').replace(',', '.') or 0),
                    'open':        float(cols[4].replace(' ', '').replace('\xa0', '').replace(',', '.') or 0),
                    'cours_veille':float(cols[3].replace(' ', '').replace('\xa0', '').replace(',', '.') or 0),
                    'volume':      int(cols[2].replace(' ', '').replace('\xa0', '') or 0),
                    'variation':   float(cols[6].replace(',', '.').replace('%', '').strip() or 0),
                })
            except:
                pass

    df = pd.DataFrame(data)
    print(f"  {len(df)} actions recuperees")
    return df


# ─── 2. Enrichir avec colonnes du dataset ────────────────────────
def build_row(sym, live_row, ref_row, today):
    """
    Construit une ligne compatible avec le dataset principal.
    ref_row = dernière ligne connue pour ce symbole (fondamentaux, high, low, etc.)
    """
    prix  = float(live_row['close_price']) if live_row['close_price'] > 0 else float(live_row['cours_veille'])
    open_ = float(live_row['open']) if live_row['open'] > 0 else prix

    row                = ref_row.to_dict()
    row['date']        = pd.Timestamp(today)
    row['close_price'] = prix
    row['open']        = open_
    row['high']        = prix   # BRVM ne donne pas high/low intraday
    row['low']         = prix
    row['volume']      = int(live_row['volume'])
    row['variation']   = float(live_row['variation'])
    row['annee']       = today.year - 1

    # ── Limit Up / Limit Down ────────────────────────────────────
    row['at_limit_up']   = 1 if live_row['variation'] >=  BRVM_LIMIT else 0
    row['at_limit_down'] = 1 if live_row['variation'] <= -BRVM_LIMIT else 0
    return row


# ─── 3. Main ─────────────────────────────────────────────────────
def main():
    today = date.today()
    print(f"\n{'='*60}")
    print(f"  BRVM Data Pipeline — {today.strftime('%d/%m/%Y')}")
    print(f"{'='*60}\n")

    # Charger dataset de référence
    df_raw = pd.read_csv(DATASET_FILE, parse_dates=['date'])
    df_raw.rename(columns={'Close': 'close_price', 'Volume': 'volume'}, inplace=True)
    d_max  = df_raw['date'].max().date()
    print(f"  Dataset actuel : jusqu'au {d_max}")

    # Charger live_updates si existe
    if LIVE_FILE.exists():
        df_existing = pd.read_csv(LIVE_FILE, parse_dates=['date'])
        dates_deja_enregistrees = set(df_existing['date'].dt.date.unique())
        print(f"  live_updates.csv : {len(df_existing)} lignes, {len(dates_deja_enregistrees)} jours")
    else:
        df_existing = pd.DataFrame()
        dates_deja_enregistrees = set()

    # Vérifier si aujourd'hui est déjà enregistré
    if today in dates_deja_enregistrees:
        print(f"\n  Aujourd'hui ({today}) est deja dans live_updates.csv. Rien a faire.")
        print(f"\n  Gap couvert : {d_max} -> {today} ({(today - d_max).days} jours)")
        return

    # Vérifier que c'est un jour de bourse (lundi=0 ... vendredi=4)
    if today.weekday() >= 5:
        print(f"\n  Aujourd'hui est un {['Lun','Mar','Mer','Jeu','Ven','Sam','Dim'][today.weekday()]}.")
        print("  La BRVM est fermee le week-end. Aucune donnee a enregistrer.")
        return

    # Scraper
    df_live = scrape_brvm_today()
    if df_live.empty:
        print("  ERREUR : Scraping echoue. Verifiez la connexion.")
        return

    # Construire les nouvelles lignes
    print(f"\n  Construction des lignes pour {today.strftime('%d/%m/%Y')}...")
    nouvelles_lignes = []
    manquants = []

    # Référence = dernière ligne connue par symbole (depuis dataset + live_updates)
    df_ref = df_raw.copy()
    if not df_existing.empty:
        df_ref = pd.concat([df_ref, df_existing]).sort_values(['symbol', 'date'])
    ref_last = df_ref.groupby('symbol').last().reset_index()

    for _, live_row in df_live.iterrows():
        sym = live_row['symbol']
        ref = ref_last[ref_last['symbol'] == sym]
        if ref.empty:
            manquants.append(sym)
            continue
        row = build_row(sym, live_row, ref.iloc[0], today)
        nouvelles_lignes.append(row)

    if not nouvelles_lignes:
        print("  Aucune ligne construite. Abandon.")
        return

    df_new = pd.DataFrame(nouvelles_lignes)

    # Appender à live_updates.csv
    if df_existing.empty:
        df_updated = df_new
    else:
        df_updated = pd.concat([df_existing, df_new], ignore_index=True)

    df_updated = df_updated.sort_values(['symbol', 'date']).drop_duplicates(
        subset=['symbol', 'date'])
    df_updated.to_csv(LIVE_FILE, index=False)

    # ── Résumé ───────────────────────────────────────────────────
    limit_ups   = df_new[df_new['at_limit_up']   == 1]['symbol'].tolist()
    limit_downs = df_new[df_new['at_limit_down'] == 1]['symbol'].tolist()

    print(f"\n  {len(nouvelles_lignes)} actions enregistrees pour {today.strftime('%d/%m/%Y')}")
    print(f"  Gap couvert : {d_max} -> {today} ({(today - d_max).days} jours)")
    print(f"  Fichier : {LIVE_FILE}  ({len(df_updated)} lignes total)\n")

    if limit_ups:
        print(f"  LIMIT UP  (+7.5%) : {', '.join(limit_ups)}")
    if limit_downs:
        print(f"  LIMIT DOWN(-7.5%) : {', '.join(limit_downs)}")

    # Top hausses / baisses du jour
    df_new_sorted = df_new.sort_values('variation', ascending=False)
    print()
    print(f"  Top 5 hausses du jour :")
    for _, r in df_new_sorted.head(5).iterrows():
        flag = ' << LIMIT UP' if r['at_limit_up'] else ''
        print(f"    {r['symbol']:<8} {r['close_price']:>8,.0f} FCFA  {r['variation']:+.2f}%{flag}")

    print(f"\n  Top 5 baisses du jour :")
    for _, r in df_new_sorted.tail(5).sort_values('variation').iterrows():
        flag = ' << LIMIT DOWN' if r['at_limit_down'] else ''
        print(f"    {r['symbol']:<8} {r['close_price']:>8,.0f} FCFA  {r['variation']:+.2f}%{flag}")

    print(f"\n  Lancez 'streamlit run dashboard_live.py' pour predire avec ces donnees.")


if __name__ == '__main__':
    main()
