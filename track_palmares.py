"""
track_palmares.py
=================
Sauvegarde les prédictions du modèle et évalue leur précision réelle
30 jours plus tard en comparant avec les prix réels BRVM.

Deux modes :

  --save   Enregistre le palmarès actuel prédit par le modèle.
           → Crée/met à jour data/palmares_suivi.csv

  --eval   Évalue les prédictions passées (>= MIN_DAYS jours).
           Pour chaque batch de prédictions suffisamment ancien :
             1. Télécharge les prix réels depuis GitHub
             2. Calcule le rendement réel de chaque titre sur 30 jours
             3. Calcule le rendement du BRVMTR sur la même période
             4. Compare rang prédit vs rang réel (Spearman)
             5. Affiche le hit-rate : % du top 5 prédit qui a battu le marché
           → Crée/met à jour data/palmares_evaluations.csv

Usage :
  python track_palmares.py --save
  python track_palmares.py --eval
  python track_palmares.py --save --eval    # les deux
  python track_palmares.py --rapport        # résumé de toutes les évaluations

Fichiers produits :
  data/palmares_suivi.csv       → prédictions sauvegardées
  data/palmares_evaluations.csv → résultats des évaluations
"""

import sys, argparse, time, warnings
from pathlib import Path
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import joblib
import requests
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / 'data'
MODELS_DIR    = BASE_DIR / 'models'
SUIVI_PATH    = DATA_DIR / 'palmares_suivi.csv'
EVAL_PATH     = DATA_DIR / 'palmares_evaluations.csv'

RAW_BASE      = "https://raw.githubusercontent.com/Fredysessie/brvm-data-public/main/data"
MIN_DAYS      = 25    # jours minimum avant d'évaluer une prédiction
HORIZON_DAYS  = 30    # horizon de prédiction
DELAY         = 0.25  # secondes entre requêtes GitHub

# Colonnes du fichier de suivi
SUIVI_COLS = [
    'prediction_date', 'symbol', 'secteur',
    'predicted_rank', 'score', 'pred_return_pct', 'pred_proba',
    'model_version', 'eval_done',
]

# ─────────────────────────────────────────────────────────────
# ARGUMENTS
# ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Suivi et évaluation du palmarès BRVM')
parser.add_argument('--save',     action='store_true', help='Sauvegarder le palmarès actuel')
parser.add_argument('--eval',     action='store_true', help='Évaluer les prédictions passées')
parser.add_argument('--rapport',  action='store_true', help='Afficher le rapport complet')
parser.add_argument('--min-days', type=int, default=MIN_DAYS,
                    help=f'Jours min avant évaluation (défaut: {MIN_DAYS})')
args = parser.parse_args()

# Si aucun argument, afficher le rapport par défaut
if not any([args.save, args.eval, args.rapport]):
    args.rapport = True

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def load_bundle():
    """Charge le dernier bundle entraîné."""
    candidates = (
        sorted(MODELS_DIR.glob('bundle_target_1m.joblib')) +
        sorted(MODELS_DIR.glob('bundle_1m_v1_*.joblib'), reverse=True)
    )
    if not candidates:
        raise FileNotFoundError(
            "Aucun bundle trouvé dans models/.\n"
            "Lancez d'abord : python run_brvm_1m.py"
        )
    path = candidates[0]
    bundle = joblib.load(path)
    return bundle, path

def load_latest_features():
    """
    Charge le dataset enrichi pour extraire les dernières features
    et calculer les prédictions actuelles.
    """
    candidates = (
        sorted(DATA_DIR.glob('dataset_enrichi_1m_latest.csv')) +
        sorted(DATA_DIR.glob('dataset_enrichi_1m_*.csv'), reverse=True)
    )
    if not candidates:
        raise FileNotFoundError("dataset_enrichi_1m_latest.csv introuvable.")
    df = pd.read_csv(candidates[0])
    df['date'] = pd.to_datetime(df['date'])
    # Normaliser nom cible
    for old, new in [('target_future_variation_30d', 'target_1m'),
                     ('target_relative', 'target_1m')]:
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)
    return df

def compute_current_palmares(bundle, df_feat):
    """
    Recalcule le palmarès actuel en utilisant les features du bundle.
    Retourne un DataFrame avec symbol, predicted_rank, score, pred_return_pct, pred_proba.
    """
    reg       = bundle['reg']
    clf       = bundle['clf']
    features  = bundle['features']
    sector_map = bundle.get('sector_map', {})

    # Dernière observation par symbole
    last_obs = df_feat.sort_values('date').groupby('symbol').last().reset_index()

    # Vérifier que les features sont disponibles
    missing = [f for f in features if f not in last_obs.columns]
    if missing:
        # Tenter de charger les fondamentaux manquants
        fund_path = DATA_DIR / 'fundamentals_brvm.csv'
        if fund_path.exists():
            fund_df = pd.read_csv(fund_path)
            last_obs = last_obs.merge(fund_df, on='symbol', how='left')

        hist_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
        if hist_path.exists():
            hf = pd.read_csv(hist_path)
            last_obs['annee'] = last_obs['date'].dt.year - 1
            last_obs = last_obs.merge(hf, on=['symbol', 'annee'], how='left')

        # Recalculer missing
        missing = [f for f in features if f not in last_obs.columns]

    if missing:
        # Remplir par 0 (neutre) les features vraiment manquantes
        for f in missing:
            last_obs[f] = 0.0

    X = last_obs[features].fillna(0).values

    pred_reg  = reg.predict(X)
    pred_prob = clf.predict_proba(X)[:, 1]

    # Score composite 60/40
    score = (pd.Series(pred_reg).rank(pct=True) * 0.60 +
             pd.Series(pred_prob).rank(pct=True) * 0.40)

    result = pd.DataFrame({
        'symbol':          last_obs['symbol'].values,
        'secteur':         last_obs['symbol'].map(sector_map).fillna('Autre').values,
        'score':           score.values,
        'pred_return_pct': pred_reg,
        'pred_proba':      pred_prob,
    })
    result = result.sort_values('score', ascending=False).reset_index(drop=True)
    result['predicted_rank'] = result.index + 1

    return result

def fetch_ohlcv(ticker, delay=DELAY):
    """Télécharge le fichier daily.csv depuis GitHub."""
    url = f"{RAW_BASE}/{ticker}/{ticker}.daily.csv"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text), parse_dates=['Date'])
        df.columns = [c.lower() for c in df.columns]
        return df.sort_values('date').reset_index(drop=True)
    except Exception:
        return None

def get_price_at(df_ohlcv, target_date, tolerance_days=5):
    """
    Retourne le prix de clôture le plus proche de target_date
    (dans une fenêtre de ±tolerance_days jours).
    """
    if df_ohlcv is None or df_ohlcv.empty:
        return None
    td = pd.Timestamp(target_date)
    window = df_ohlcv[
        (df_ohlcv['date'] >= td - timedelta(days=tolerance_days)) &
        (df_ohlcv['date'] <= td + timedelta(days=tolerance_days))
    ]
    if window.empty:
        return None
    # Prendre le jour le plus proche de target_date
    idx = (window['date'] - td).abs().idxmin()
    return window.loc[idx, 'close']

# ─────────────────────────────────────────────────────────────
# MODE --save : Enregistrer le palmarès actuel
# ─────────────────────────────────────────────────────────────
if args.save:
    print("=" * 60)
    print("SAUVEGARDE DU PALMARES ACTUEL")
    print("=" * 60)

    # Charger bundle + dataset
    try:
        bundle, bundle_path = load_bundle()
        print(f"  Bundle : {bundle_path.name}")
        print(f"  Entraîné le : {bundle.get('trained_at', 'inconnu')}")
    except FileNotFoundError as e:
        print(f"  ERREUR : {e}")
        sys.exit(1)

    try:
        df_feat = load_latest_features()
        last_date = df_feat['date'].max()
        print(f"  Données jusqu'au : {last_date.date()}")
    except FileNotFoundError as e:
        print(f"  ERREUR : {e}")
        sys.exit(1)

    # Calculer le palmarès
    palmares = compute_current_palmares(bundle, df_feat)
    today    = datetime.now().strftime('%Y-%m-%d')
    version  = bundle.get('version', 'v1_1m')

    print(f"\n  Palmarès calculé : {len(palmares)} actions")
    print(f"  Date prédiction  : {today}")

    # Afficher les top 10
    print(f"\n  Top 10 prédit :")
    print(f"  {'Rang':<5} {'Symbole':<8} {'Secteur':<18} {'Alpha%':>8} {'Prob%':>7} {'Score':>7}")
    print(f"  {'-'*56}")
    for _, row in palmares.head(10).iterrows():
        print(f"  {int(row['predicted_rank']):<5} {row['symbol']:<8} {row['secteur']:<18} "
              f"{row['pred_return_pct']:>7.2f}% {row['pred_proba']*100:>6.1f}% "
              f"{row['score']:>7.3f}")

    # Construire les lignes à sauvegarder
    rows = []
    for _, row in palmares.iterrows():
        rows.append({
            'prediction_date': today,
            'symbol':          row['symbol'],
            'secteur':         row['secteur'],
            'predicted_rank':  int(row['predicted_rank']),
            'score':           round(float(row['score']), 4),
            'pred_return_pct': round(float(row['pred_return_pct']), 4),
            'pred_proba':      round(float(row['pred_proba']), 4),
            'model_version':   version,
            'eval_done':       False,
        })

    df_new = pd.DataFrame(rows)

    # Charger le suivi existant
    if SUIVI_PATH.exists():
        df_suivi = pd.read_csv(SUIVI_PATH)
        # Éviter les doublons pour la même date
        df_suivi = df_suivi[df_suivi['prediction_date'] != today]
        df_suivi = pd.concat([df_suivi, df_new], ignore_index=True)
    else:
        df_suivi = df_new

    df_suivi.to_csv(SUIVI_PATH, index=False)
    print(f"\n  Sauvegardé : {SUIVI_PATH}")
    print(f"  Total enregistrements : {len(df_suivi)}")
    print(f"  Dates distinctes      : {df_suivi['prediction_date'].nunique()}")
    print(f"\n  Prochain check dans ~30 jours avec : python track_palmares.py --eval")

# ─────────────────────────────────────────────────────────────
# MODE --eval : Évaluer les prédictions passées
# ─────────────────────────────────────────────────────────────
if args.eval:
    print("\n" + "=" * 60)
    print("EVALUATION DES PREDICTIONS PASSEES")
    print("=" * 60)

    if not SUIVI_PATH.exists():
        print("  Aucun palmarès sauvegardé. Lancez d'abord --save.")
        sys.exit(0)

    df_suivi = pd.read_csv(SUIVI_PATH)
    df_suivi['prediction_date'] = pd.to_datetime(df_suivi['prediction_date'])

    today        = pd.Timestamp(datetime.now().date())
    min_age      = timedelta(days=args.min_days)
    cutoff_date  = today - min_age

    # Batches à évaluer (prédictions suffisamment anciennes + pas encore évaluées)
    pending = df_suivi[
        (df_suivi['prediction_date'] <= cutoff_date) &
        (df_suivi['eval_done'] == False)
    ]

    if pending.empty:
        print(f"  Aucune prédiction à évaluer (>= {args.min_days} jours).")
        n_done = (df_suivi['eval_done'] == True).sum()
        if n_done > 0:
            print(f"  {n_done} prédictions déjà évaluées → utilisez --rapport")
        else:
            next_batch = df_suivi['prediction_date'].min()
            if not pd.isna(next_batch):
                eval_date = next_batch + timedelta(days=args.min_days)
                print(f"  Prochaine évaluation possible le : {eval_date.date()}")
        sys.exit(0)

    batch_dates = sorted(pending['prediction_date'].unique())
    print(f"  {len(batch_dates)} batch(es) à évaluer : {[str(d.date()) for d in batch_dates]}")

    all_eval_rows = []

    for pred_date in batch_dates:
        eval_date_target = pred_date + timedelta(days=HORIZON_DAYS)
        batch   = pending[pending['prediction_date'] == pred_date].copy()
        symbols = batch['symbol'].tolist()

        print(f"\n  ── Batch {pred_date.date()} (évaluation sur {eval_date_target.date()}) ──")
        print(f"     {len(symbols)} symboles")

        # Télécharger OHLCV pour chaque symbole + BRVMTR
        print(f"     Téléchargement des prix réels...")
        prices = {}
        for ticker in symbols + ['BRVMTR']:
            df_ohlcv = fetch_ohlcv(ticker)
            if df_ohlcv is not None:
                p0 = get_price_at(df_ohlcv, pred_date)
                p1 = get_price_at(df_ohlcv, eval_date_target)
                if p0 and p1 and p0 > 0:
                    prices[ticker] = {
                        'price_0': p0,
                        'price_1': p1,
                        'return':  (p1 / p0 - 1) * 100
                    }
            time.sleep(DELAY)

        # Rendement marché BRVMTR sur la même période
        market_ret = prices.get('BRVMTR', {}).get('return', 0.0)
        print(f"     BRVMTR sur période : {market_ret:+.2f}%")

        # Calculer les métriques par symbole
        eval_rows = []
        actual_rets = {}

        for _, row in batch.iterrows():
            sym = row['symbol']
            if sym in prices:
                actual_ret   = prices[sym]['return']
                alpha        = actual_ret - market_ret
                beat_market  = alpha > 0
            else:
                actual_ret  = np.nan
                alpha       = np.nan
                beat_market = np.nan

            actual_rets[sym] = actual_ret if not np.isnan(actual_ret) else np.nan

            eval_rows.append({
                'prediction_date':  str(pred_date.date()),
                'eval_date':        str(eval_date_target.date()),
                'symbol':           sym,
                'secteur':          row['secteur'],
                'predicted_rank':   row['predicted_rank'],
                'score':            row['score'],
                'pred_return_pct':  row['pred_return_pct'],
                'pred_proba':       row['pred_proba'],
                'actual_return_pct': round(actual_ret, 4) if not np.isnan(actual_ret) else np.nan,
                'market_return_pct': round(market_ret, 4),
                'alpha_pct':         round(alpha, 4) if not np.isnan(alpha) else np.nan,
                'beat_market':       bool(beat_market) if not np.isnan(beat_market) else np.nan,
                'model_version':    row['model_version'],
            })

        # Spearman entre rang prédit et rendement réel
        eval_df  = pd.DataFrame(eval_rows).dropna(subset=['actual_return_pct'])
        sp, _    = spearmanr(eval_df['predicted_rank'], eval_df['actual_return_pct'])
        # Note: rang prédit croissant = meilleur en bas → on inverse pour que
        # un bon palmarès donne un Spearman positif
        sp_corr  = -sp  # predicted_rank 1 = meilleur → corrélation inverse avec rendement

        # Hit-rate : % du top 5 prédit qui a battu le marché
        top5     = eval_df[eval_df['predicted_rank'] <= 5]
        hit_rate = top5['beat_market'].mean() if len(top5) > 0 else np.nan

        # Hit-rate top 10
        top10    = eval_df[eval_df['predicted_rank'] <= 10]
        hit_10   = top10['beat_market'].mean() if len(top10) > 0 else np.nan

        # Résumé du batch
        print(f"\n     RÉSULTATS ({eval_df['symbol'].nunique()} symboles évalués) :")
        print(f"       Spearman prédit vs réel   : {sp_corr:+.4f}")
        print(f"       Hit-rate top 5 (vs marché): {hit_rate*100:.0f}%" if not np.isnan(hit_rate) else "       Hit-rate top 5 : N/A")
        print(f"       Hit-rate top 10            : {hit_10*100:.0f}%" if not np.isnan(hit_10) else "       Hit-rate top 10 : N/A")
        print(f"       Rendement moyen marché     : {market_ret:+.2f}%")
        print(f"\n       Top 5 prédit → résultat réel :")
        print(f"       {'Rang':>4} {'Sym':<7} {'Prédit%':>8} {'Réel%':>8} {'Alpha%':>8} {'Battu?':>7}")
        print(f"       {'-'*48}")
        for _, r in eval_df[eval_df['predicted_rank'] <= 5].sort_values('predicted_rank').iterrows():
            battu = "✓" if r['beat_market'] else "✗"
            print(f"       {int(r['predicted_rank']):>4} {r['symbol']:<7} "
                  f"{r['pred_return_pct']:>7.2f}% {r['actual_return_pct']:>7.2f}% "
                  f"{r['alpha_pct']:>7.2f}% {battu:>7}")

        # Ajouter la colonne batch_spearman à chaque ligne
        for row in eval_rows:
            row['batch_spearman'] = round(sp_corr, 4)
            row['batch_hit_top5'] = round(hit_rate, 4) if not np.isnan(hit_rate) else np.nan
            row['batch_hit_top10']= round(hit_10,  4) if not np.isnan(hit_10)  else np.nan

        all_eval_rows.extend(eval_rows)

        # Marquer comme évalué dans le suivi
        mask = (df_suivi['prediction_date'] == pred_date) & (df_suivi['eval_done'] == False)
        df_suivi.loc[mask, 'eval_done'] = True

    # Sauvegarder les évaluations
    df_evals_new = pd.DataFrame(all_eval_rows)
    if EVAL_PATH.exists():
        df_evals = pd.read_csv(EVAL_PATH)
        df_evals = pd.concat([df_evals, df_evals_new], ignore_index=True)
    else:
        df_evals = df_evals_new

    df_evals.to_csv(EVAL_PATH, index=False)
    df_suivi.to_csv(SUIVI_PATH, index=False)

    print(f"\n  Évaluations sauvegardées : {EVAL_PATH}")
    print(f"  Suivi mis à jour         : {SUIVI_PATH}")

# ─────────────────────────────────────────────────────────────
# MODE --rapport : Résumé de toutes les évaluations
# ─────────────────────────────────────────────────────────────
if args.rapport:
    print("\n" + "=" * 60)
    print("RAPPORT PALMARES — TOUTES LES EVALUATIONS")
    print("=" * 60)

    # ── Suivi général ─────────────────────────────────────────
    if SUIVI_PATH.exists():
        df_suivi = pd.read_csv(SUIVI_PATH)
        df_suivi['prediction_date'] = pd.to_datetime(df_suivi['prediction_date'])
        n_dates    = df_suivi['prediction_date'].nunique()
        n_eval     = (df_suivi['eval_done'] == True).sum()
        n_pending  = (df_suivi['eval_done'] == False).sum()
        print(f"\n  Prédictions sauvegardées : {len(df_suivi)} lignes")
        print(f"  Dates distinctes         : {n_dates}")
        print(f"  Évaluées                 : {n_eval}")
        print(f"  En attente               : {n_pending}")
    else:
        print("  Aucun suivi trouvé. Lancez : python track_palmares.py --save")

    # ── Résultats des évaluations ─────────────────────────────
    if EVAL_PATH.exists():
        df_evals = pd.read_csv(EVAL_PATH)
        df_evals['prediction_date'] = pd.to_datetime(df_evals['prediction_date'])

        batches = df_evals.groupby('prediction_date').first().reset_index()

        print(f"\n  ── Résultats par batch ──────────────────────────")
        print(f"  {'Date pred':<12} {'Spearman':>9} {'Hit@5':>7} {'Hit@10':>7} {'Mkt%':>7}")
        print(f"  {'-'*46}")
        for _, b in batches.iterrows():
            sp   = b.get('batch_spearman', np.nan)
            h5   = b.get('batch_hit_top5', np.nan)
            h10  = b.get('batch_hit_top10', np.nan)
            mkt  = b.get('market_return_pct', np.nan)
            icon = "✅" if (not np.isnan(sp) and sp > 0) else "❌"
            sp_str  = f"{sp:+.4f}" if not np.isnan(sp)  else "  N/A  "
            h5_str  = f"{h5*100:.0f}%"  if not np.isnan(h5)  else " N/A"
            h10_str = f"{h10*100:.0f}%" if not np.isnan(h10) else " N/A"
            mkt_str = f"{mkt:+.1f}%"   if not np.isnan(mkt)  else " N/A"
            print(f"  {icon} {str(b['prediction_date'].date()):<11} {sp_str:>9} "
                  f"{h5_str:>7} {h10_str:>7} {mkt_str:>7}")

        # ── Moyennes globales ─────────────────────────────────
        sp_all  = batches['batch_spearman'].dropna()
        h5_all  = batches['batch_hit_top5'].dropna()
        h10_all = batches['batch_hit_top10'].dropna()

        if len(sp_all) > 0:
            sp_pos = (sp_all > 0).mean() * 100
            print(f"\n  ── Moyennes globales ({len(sp_all)} batches) ──────────────")
            print(f"  Spearman moyen    : {sp_all.mean():+.4f} ± {sp_all.std():.4f}")
            print(f"  Batches positifs  : {sp_pos:.0f}%")
            if len(h5_all) > 0:
                print(f"  Hit-rate top 5    : {h5_all.mean()*100:.0f}%")
            if len(h10_all) > 0:
                print(f"  Hit-rate top 10   : {h10_all.mean()*100:.0f}%")

        # ── Actions les plus souvent en top 5 ─────────────────
        top5_records = df_evals[df_evals['predicted_rank'] <= 5]
        if not top5_records.empty:
            print(f"\n  ── Actions les plus souvent prédites top 5 ──────")
            top5_counts = top5_records.groupby('symbol').agg(
                fois_top5=('symbol', 'count'),
                fois_battu_marche=('beat_market', 'sum'),
                alpha_moyen=('alpha_pct', 'mean'),
            ).sort_values('fois_top5', ascending=False)
            print(f"  {'Symbole':<8} {'Top5':>6} {'Battu%':>8} {'Alpha moy':>10}")
            print(f"  {'-'*36}")
            for sym, row in top5_counts.head(10).iterrows():
                hit = row['fois_battu_marche'] / row['fois_top5'] * 100
                print(f"  {sym:<8} {int(row['fois_top5']):>6} {hit:>7.0f}% "
                      f"{row['alpha_moyen']:>9.2f}%")
    else:
        print("\n  Aucune évaluation encore. Revenez dans 30 jours avec : --eval")

    print(f"\n  Fichiers :")
    print(f"    {SUIVI_PATH}")
    print(f"    {EVAL_PATH}")
