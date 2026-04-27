#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
📊 BRVM Raw Data Downloader
🎯 Télécharge tous les tickers → 1 fichier Excel unique
❌ Données brutes uniquement (pas de features, pas de target)
"""

import pandas as pd
import requests
import time
from pathlib import Path
from io import StringIO

# ===============================
# CONFIGURATION
# ===============================
CONFIG = {
    "API_BASE": "https://api.github.com/repos/Fredysessie/brvm-data-public/contents/data",
    "RAW_BASE": "https://raw.githubusercontent.com/Fredysessie/brvm-data-public/main/data",
    "OUTPUT_FILE": "BRVM_DONNEES_BRUTES.xlsx",
    "DATE_START": "2000-01-01",
    "DATE_END": "2026-01-01",
    "FREQUENCY": "daily",  # daily, weekly, monthly...
    "DELAY": 0.3
}

# ===============================
# RÉCUPÉRATION DES TICKERS
# ===============================
def get_tickers():
    print("🔎 Récupération des tickers...")

    try:
        response = requests.get(CONFIG["API_BASE"], headers={
            "User-Agent": "BRVM-Downloader"
        })
        response.raise_for_status()

        items = response.json()
        tickers = []

        for item in items:
            if item["type"] == "dir" and item["name"] != "currency_data":
                ticker = item["name"]
                url = f"{CONFIG['RAW_BASE']}/{ticker}/{ticker}.{CONFIG['FREQUENCY']}.csv"
                tickers.append({
                    "ticker": ticker,
                    "url": url
                })

        print(f"✅ {len(tickers)} tickers trouvés\n")
        return tickers

    except Exception as e:
        print(f"❌ Erreur API : {e}")
        return []

# ===============================
# TÉLÉCHARGEMENT DES DONNÉES
# ===============================
def download_data(ticker_info):
    ticker = ticker_info["ticker"]
    url = ticker_info["url"]

    try:
        response = requests.get(url, timeout=30)

        if response.status_code == 404:
            return None

        response.raise_for_status()

        df = pd.read_csv(
            StringIO(response.text),
            parse_dates=["Date"]
        )

        if df.empty or "Date" not in df.columns:
            return None

        # Filtrage dates
        if CONFIG["DATE_START"]:
            df = df[df["Date"] >= pd.to_datetime(CONFIG["DATE_START"])]

        if CONFIG["DATE_END"]:
            df = df[df["Date"] <= pd.to_datetime(CONFIG["DATE_END"])]

        if df.empty:
            return None

        df = df.sort_values("Date").reset_index(drop=True)
        return df

    except Exception:
        return None

# ===============================
# EXPORT EXCEL
# ===============================
def export_excel(all_data: dict[str, pd.DataFrame]):
    
    if not all_data:
        print("❌ Aucune donnée à exporter")
        return

    output_path = Path(CONFIG["OUTPUT_FILE"])
    print(f"\n💾 Export vers {output_path}...")

    try:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

            # Onglet résumé
            summary = []
            for ticker, df in all_data.items():
                summary.append({
                    "Ticker": ticker,
                    "Nb_lignes": len(df),
                    "Date_debut": df["Date"].min(),
                    "Date_fin": df["Date"].max()
                })

            summary_df = pd.DataFrame(summary)
            summary_df.to_excel(writer, sheet_name="SUMMARY", index=False)

            # Données par ticker
            for ticker, df in all_data.items():
                df.to_excel(writer, sheet_name=ticker[:31], index=False)

        print("✅ Export réussi")
        print(f"📁 Fichier : {output_path.resolve()}")

    except Exception as e:
        print(f"❌ Erreur export : {e}")

# ===============================
# MAIN
# ===============================
def main():

    print("🚀 BRVM DATA DOWNLOADER")
    print(f"📅 Période : {CONFIG['DATE_START']} → {CONFIG['DATE_END']}")
    print(f"📊 Fréquence : {CONFIG['FREQUENCY']}")
    print(f"📁 Sortie : {CONFIG['OUTPUT_FILE']}")
    print("=" * 60)

    tickers = get_tickers()

    if not tickers:
        print("❌ Aucun ticker trouvé")
        return

    all_data = {}

    for i, info in enumerate(tickers, 1):
        ticker = info["ticker"]

        print(f"[{i:02d}/{len(tickers)}] {ticker:10s}...", end=" ")

        df = download_data(info)

        if df is not None:
            all_data[ticker] = df
            print(f"✅ {len(df)} lignes")
        else:
            print("❌")

        time.sleep(CONFIG["DELAY"])

    print("\n📊 Export final...")
    export_excel(all_data)

    print("\n🎉 TERMINÉ")

# ===============================
# EXECUTION
# ===============================
if __name__ == "__main__":
    main()