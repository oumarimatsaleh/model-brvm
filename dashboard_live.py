"""
BRVM Live Dashboard — Marché en Temps Réel + Prédictions ML
============================================================
Lancement :
    streamlit run dashboard_live.py
"""

import warnings, time
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import plotly.graph_objects as go
import plotly.express as px
from bs4 import BeautifulSoup
from pathlib import Path
from datetime import datetime, timedelta
from brvm_features import add_brvm_features

# ─── CONFIG PAGE ─────────────────────────────────────────────
st.set_page_config(
    page_title  = "BRVM Live — ML Dashboard",
    page_icon   = "📈",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ─── CSS CUSTOM ──────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        border-left: 4px solid #00d4aa;
    }
    .hausse { color: #00d4aa; font-weight: bold; font-size: 18px; }
    .baisse { color: #ff4b4b; font-weight: bold; font-size: 18px; }
    .neutre { color: #ffa500; font-weight: bold; font-size: 18px; }
    .stDataFrame { font-size: 13px; }
    div[data-testid="stMetricValue"] { font-size: 24px; }
</style>
""", unsafe_allow_html=True)

MODELS_DIR   = Path('models')
DATA_DIR     = Path('data')
DATASET_FILE = 'dataset_enrichi_1m_latest.csv'
DATE_FMT     = "DD/MM/YYYY"

HORIZON_CONFIG = {
    '3j':   {'label': '3 Jours',   'days': 3,   'color': '#00d4aa'},
    '1sem': {'label': '1 Semaine', 'days': 7,   'color': '#4c9be8'},
    '1m':   {'label': '1 Mois',    'days': 30,  'color': '#9b59b6'},
    '3m':   {'label': '3 Mois',    'days': 90,  'color': '#e67e22'},
    '6m':   {'label': '6 Mois',    'days': 180, 'color': '#e74c3c'},
    '12m':  {'label': '12 Mois',   'days': 365, 'color': '#f1c40f'},
}

# ─── CHARGEMENT BUNDLES (cache 1h) ───────────────────────────
@st.cache_resource
def load_bundles():
    bundles = {}
    for h in HORIZON_CONFIG:
        p = MODELS_DIR / f'bundle_target_{h}.joblib'
        if p.exists():
            bundles[h] = joblib.load(p)
    return bundles

# ─── SCRAPING BRVM (cache 5 min) ─────────────────────────────
@st.cache_data(ttl=300)
def scrape_brvm():
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        r = requests.get(
            'https://www.brvm.org/fr/cours-actions/0',
            headers=headers, timeout=15, verify=False
        )
        soup = BeautifulSoup(r.text, 'html.parser')
        tables = soup.find_all('table')

        # Table principale (index 3)
        main_table = tables[3]
        rows = main_table.find_all('tr')[1:]  # skip header

        data = []
        for row in rows:
            cols = [td.get_text(strip=True) for td in row.find_all('td')]
            if len(cols) >= 7:
                try:
                    data.append({
                        'symbol':       cols[0].strip(),
                        'nom':          cols[1].strip(),
                        'volume':       int(cols[2].replace(' ', '').replace('\xa0','') or 0),
                        'cours_veille': float(cols[3].replace(' ', '').replace('\xa0','').replace(',', '.') or 0),
                        'cours_open':   float(cols[4].replace(' ', '').replace('\xa0','').replace(',', '.') or 0),
                        'cours_close':  float(cols[5].replace(' ', '').replace('\xa0','').replace(',', '.') or 0),
                        'variation':    float(cols[6].replace(',', '.').replace('%', '').strip() or 0),
                    })
                except:
                    pass

        df = pd.DataFrame(data)

        # Top5 / Flop5
        top5_table  = tables[0]
        flop5_table = tables[1]

        def parse_mini(t):
            rows = t.find_all('tr')[1:]
            res = []
            for row in rows:
                cols = [td.get_text(strip=True) for td in row.find_all('td')]
                if len(cols) >= 3:
                    try:
                        res.append({
                            'symbol': cols[0],
                            'cours':  float(cols[1].replace(' ','').replace('\xa0','').replace(',','.')),
                            'var':    float(cols[2].replace(',','.').replace('%','').strip()),
                        })
                    except:
                        pass
            return res

        top5  = parse_mini(top5_table)
        flop5 = parse_mini(flop5_table)

        # Activite marche
        market_table = tables[2]
        mrows = market_table.find_all('tr')
        market_info = {}
        for mr in mrows:
            cols = [td.get_text(strip=True) for td in mr.find_all('td')]
            if len(cols) >= 2:
                market_info[cols[0]] = cols[1]

        return df, top5, flop5, market_info, datetime.now()

    except Exception as e:
        return pd.DataFrame(), [], [], {}, datetime.now()


# ─── 1. CHARGEMENT BRUT (CSV + fondamentaux, sans feature engineering) ────────
@st.cache_data(ttl=3600)
def load_raw_data():
    df = pd.read_csv(DATA_DIR / DATASET_FILE, parse_dates=['date'])
    df.rename(columns={'Close': 'close_price', 'Volume': 'volume'}, inplace=True)
    fund_path = DATA_DIR / 'fundamentals_brvm.csv'
    if fund_path.exists():
        df = df.merge(pd.read_csv(fund_path), on='symbol', how='left')
    hist_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
    if hist_path.exists():
        df_h = pd.read_csv(hist_path)
        df['annee'] = df['date'].dt.year - 1
        df = df.merge(df_h, on=['symbol', 'annee'], how='left')
    return df


# ─── 2. FEATURE ENGINEERING PUR (pas de cache — appelé par les fonctions cachées)
def _engineer_features(df):
    def _rsi(s, w):
        d = s.diff()
        return 100 - 100 / (1 + d.clip(lower=0).rolling(w).mean() /
                               ((-d.clip(upper=0)).rolling(w).mean() + 1e-9))
    chunks = []
    for sym, g in df.groupby('symbol'):
        g = g.sort_values('date').copy()
        p = g['close_price']
        o = g['open'] if 'open' in g.columns else p
        g['lr_1d'] = np.log(p / (p.shift(1) + 1e-9))
        for w in [20, 60, 90, 120, 180, 240, 360, 480, 720]:
            g[f'mom_{w}d'] = p.pct_change(w)
        g['mom_12m_vs_1m']  = g['mom_360d'] / (abs(g['mom_20d'])  + 1e-9)
        g['mom_24m_vs_6m']  = g['mom_720d'] / (abs(g['mom_180d']) + 1e-9)
        g['mom_24m_vs_12m'] = g['mom_720d'] / (abs(g['mom_360d']) + 1e-9)
        g['mom_6m_vs_3m']   = g['mom_180d'] / (abs(g['mom_90d'])  + 1e-9)
        g['mom_12m_vs_3m']  = g['mom_360d'] / (abs(g['mom_90d'])  + 1e-9)
        for w in [5, 10, 20, 60, 90, 120, 180, 240]:
            g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()
        g['vol_ratio_5_20']  = g['vol_5d']  / (g['vol_20d']  + 1e-9)
        g['vol_ratio_20_90'] = g['vol_20d'] / (g['vol_90d']  + 1e-9)
        for rw in [14, 28, 63, 126]:
            g[f'rsi_{rw}'] = _rsi(p, rw)
        ema20  = p.ewm(span=20,  adjust=False).mean()
        ema50  = p.ewm(span=50,  adjust=False).mean()
        ema100 = p.ewm(span=100, adjust=False).mean()
        ema200 = p.ewm(span=200, adjust=False).mean()
        g['price_vs_ema20']  = p / (ema20  + 1e-9) - 1
        g['price_vs_ema50']  = p / (ema50  + 1e-9) - 1
        g['price_vs_ema100'] = p / (ema100 + 1e-9) - 1
        g['price_vs_ema200'] = p / (ema200 + 1e-9) - 1
        g['ema20_vs_ema200'] = ema20 / (ema200 + 1e-9) - 1
        sma60  = p.rolling(60).mean()
        sma120 = p.rolling(120).mean()
        sma200 = p.rolling(200, min_periods=100).mean()
        g['price_vs_sma60']  = p / (sma60  + 1e-9) - 1
        g['price_vs_sma120'] = p / (sma120 + 1e-9) - 1
        g['price_vs_sma200'] = p / (sma200 + 1e-9) - 1
        g['zscore_60d']  = (p - sma60)  / (p.rolling(60).std()  + 1e-9)
        g['zscore_120d'] = (p - sma120) / (p.rolling(120).std() + 1e-9)
        v = g['volume']
        g['vol_ratio_90d']  = v / (v.rolling(90).mean()  + 1e-9)
        g['vol_ratio_180d'] = v / (v.rolling(180).mean() + 1e-9)
        g['log_volume']     = np.log1p(v)
        g['mom360_x_vol180'] = g['mom_360d'] * g['vol_180d']
        g['mom180_x_vol90']  = g['mom_180d'] * g['vol_90d']
        g['jour_mois']    = g['date'].dt.day
        g['jour_semaine'] = g['date'].dt.dayofweek
        for w in [1, 2, 3, 5, 7]:
            g[f'ret_{w}d'] = p.pct_change(w)
        lr1d = np.log(p / (p.shift(1) + 1e-9))
        for w in [3, 5, 7]:
            g[f'vol_{w}d'] = lr1d.rolling(w).std()
        ema3 = p.ewm(span=3, adjust=False).mean()
        ema5 = p.ewm(span=5, adjust=False).mean()
        g['price_vs_ema3'] = p / (ema3 + 1e-9) - 1
        g['price_vs_ema5'] = p / (ema5 + 1e-9) - 1
        if 'high' in g.columns and 'low' in g.columns:
            h_col = g['high']; l_col = g['low']
            g['hl_ratio']    = (h_col - l_col) / (p + 1e-9)
            g['close_vs_hl'] = (p - l_col)     / (h_col - l_col + 1e-9)
            if 'open' in g.columns:
                g['body_ratio'] = (p - o) / (h_col - l_col + 1e-9)
        if 'open' in g.columns:
            g['gap_open'] = (o - p.shift(1)) / (p.shift(1) + 1e-9)
        delta = p.diff()
        for rw_short in [7, 10]:
            gain = delta.clip(lower=0).rolling(rw_short).mean()
            loss = (-delta.clip(upper=0)).rolling(rw_short).mean()
            g[f'rsi_{rw_short}'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        chunks.append(g)
    return pd.concat(chunks).sort_values(['symbol', 'date'])


# ─── 3. FEATURES COMPLÈTES HISTORIQUES (cachées 1h) ──────────────────────────
@st.cache_data(ttl=3600, show_spinner="Chargement des données ML...")
def load_full_features():
    df = _engineer_features(load_raw_data())
    df = add_brvm_features(df)
    return df


# ─── 4. INFÉRENCE SUR UN 'LAST OBS' ──────────────────────────────────────────
def _run_predictions(last, _bundles):
    results = {}
    for h, bundle in _bundles.items():
        features = bundle['features']
        avail    = [f for f in features if f in last.columns]
        missing  = [f for f in features if f not in last.columns]
        df_p = last[['symbol'] + avail].dropna(subset=avail).copy()
        df_p = df_p.merge(last[['symbol', 'close_price', 'date']], on='symbol', how='left')
        if df_p.empty:
            continue
        X = df_p[avail].values
        df_p['pred_alpha']   = bundle['reg'].predict(X)
        df_p['prob_hausse']  = bundle['clf'].predict_proba(X)[:, 1] * 100
        df_p['score_alpha']  = (df_p['pred_alpha'] - 0.5) * 200   # centré sur 0, échelle -100 à +100
        df_p['score']        = (df_p['pred_alpha'].rank(pct=True) * 0.60 +
                                df_p['prob_hausse'].rank(pct=True) * 0.40)
        df_p['secteur']      = df_p['symbol'].map(bundle['sector_map']).fillna('Autre')
        df_p['liquide']      = df_p['symbol'].isin(bundle['liquid_symbols'])
        df_p['decision']     = df_p['prob_hausse'].apply(
            lambda x: 'HAUSSE' if x >= 53 else ('BAISSE' if x <= 47 else 'NEUTRE'))
        df_p['missing_feat'] = len(missing)
        results[h] = df_p.sort_values('score', ascending=False).reset_index(drop=True)
    return results


# ─── 5. PRÉDICTIONS SUR DERNIÈRE DATE (cachées 1h) ───────────────────────────
@st.cache_data(ttl=3600)
def compute_predictions(_bundles):
    df_feat = load_full_features()
    last    = (df_feat.replace([np.inf, -np.inf], np.nan)
                      .groupby('symbol').last().reset_index())
    return _run_predictions(last, _bundles), last


# ─── 6. PRÉDICTIONS BACKTEST (date passée) ───────────────────────────────────
def predict_on_date(_bundles, target_date):
    df_feat   = load_full_features()
    target_ts = pd.Timestamp(target_date)
    df_to     = df_feat[df_feat['date'] <= target_ts]
    if df_to.empty:
        return {}, pd.DataFrame()
    last = (df_to.replace([np.inf, -np.inf], np.nan)
                 .groupby('symbol').last().reset_index())
    return _run_predictions(last, _bundles), last


# ─── 7. PRÉDICTIONS AVEC PRIX LIVE (date future / aujourd'hui) ───────────────
@st.cache_data(ttl=300, show_spinner="Calcul avec les prix live...")
def predict_with_live_prices(_bundles, df_live):
    """
    Injecte les prix live de brvm.org comme dernière observation de chaque action,
    recompute les features sur les 750 derniers jours + la ligne live,
    et retourne les prédictions basées sur les prix d'aujourd'hui.
    """
    LOOKBACK  = 750                              # fenêtre max des rolling windows
    df_raw    = load_raw_data()
    today_ts  = pd.Timestamp(datetime.now().date())
    d_max_raw = df_raw['date'].max()

    # ── Gap filling : charger les jours accumulés depuis la dernière MAJ ──
    gap_path = DATA_DIR / 'live_updates.csv'
    if gap_path.exists():
        df_gap = pd.read_csv(gap_path, parse_dates=['date'])
        # Garder uniquement les jours APRÈS le dataset (évite doublons)
        df_gap = df_gap[df_gap['date'] > d_max_raw]
        # Garder uniquement les jours AVANT aujourd'hui (aujourd'hui = prix live)
        df_gap = df_gap[df_gap['date'] < today_ts]
        if not df_gap.empty:
            df_raw = pd.concat([df_raw, df_gap], ignore_index=True).sort_values(
                ['symbol', 'date']).drop_duplicates(subset=['symbol', 'date'])

    chunks = []
    for sym, g in df_raw.groupby('symbol'):
        g        = g.sort_values('date').copy()
        g_recent = g.tail(LOOKBACK).copy()

        # Récupérer le prix live pour ce symbole
        row_live = df_live[df_live['symbol'] == sym]
        if not row_live.empty:
            r    = row_live.iloc[0]
            prix = float(r['cours_close']) if r['cours_close'] > 0 else float(r['cours_veille'])
            if prix > 0:
                new_row              = g.iloc[-1].to_dict()   # hérite de tous les fondamentaux
                new_row['date']      = today_ts
                new_row['close_price'] = prix
                new_row['volume']    = int(r.get('volume', 0))
                open_p               = r.get('cours_open', 0)
                new_row['open']      = float(open_p) if open_p > 0 else prix
                new_row['high']      = prix
                new_row['low']       = prix
                new_row['annee']     = today_ts.year - 1
                g_recent = pd.concat(
                    [g_recent, pd.DataFrame([new_row])],
                    ignore_index=True
                )

        chunks.append(g_recent)

    df_combined = pd.concat(chunks).sort_values(['symbol', 'date'])
    df_feat     = _engineer_features(df_combined)
    df_feat     = add_brvm_features(df_feat)
    last        = (df_feat.replace([np.inf, -np.inf], np.nan)
                          .groupby('symbol').last().reset_index())
    return _run_predictions(last, _bundles), last


# ─── 8. PRÉDICTIONS SUR UNE PÉRIODE [start → end] ────────────────────────────
def predict_for_period(_bundles, start_date, end_date, df_live=None):
    """
    Prédit les meilleures actions pour la période [start_date → end_date].

    Logique :
    - Données utilisées = clôtures disponibles la VEILLE de start_date
    - Si start_date > dataset max ET df_live disponible → prix live injectés
    - Si end_date <= dataset max → retours réels calculés (validation)
    - Si end_date > dataset max  → prédictions pures (futur)

    Retourne (preds_dict, actual_returns_dict)
    où actual_returns_dict = {symbol: retour_reel_%} ou {} si futur
    """
    df_feat_all = load_full_features()
    d_max_data  = df_feat_all['date'].max().date()

    # ── Données pour la prédiction (veille de start_date) ──────
    cutoff = start_date - timedelta(days=1)

    if cutoff > d_max_data:
        # Start dans le futur → utiliser prix live si disponibles
        if df_live is not None and not df_live.empty:
            preds, last = predict_with_live_prices(_bundles, df_live)
        else:
            preds, last = compute_predictions(_bundles)
    else:
        preds, last = predict_on_date(_bundles, cutoff)

    # ── Retours réels si end_date est connu (passé) ─────────────
    actual = {}
    if end_date <= d_max_data:
        for sym in last['symbol'].tolist():
            df_s = df_feat_all[df_feat_all['symbol'] == sym].sort_values('date')
            before = df_s[df_s['date'] <= pd.Timestamp(start_date)]
            after  = df_s[df_s['date'] <= pd.Timestamp(end_date)]
            if before.empty or after.empty:
                continue
            p_start = before.iloc[-1]['close_price']
            p_end   = after.iloc[-1]['close_price']
            if p_start > 0:
                actual[sym] = round((p_end / p_start - 1) * 100, 2)

    return preds, actual


# ═══════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("📈 BRVM ML")
    st.markdown("---")

    page = st.radio("Navigation", [
        "🏠 Marché en Direct",
        "🤖 Prédictions ML",
        "🔍 Analyse par Action",
        "📊 Performance Modèle",
    ])

    st.markdown("---")

    # ── Sélecteur horizon (global) ────────────────────────────
    st.markdown("### ⚡ Horizon ML")
    horizon_global = st.radio(
        "Horizon de prédiction",
        options=list(HORIZON_CONFIG.keys()),
        format_func=lambda h: f"{HORIZON_CONFIG[h]['label']} ({h})",
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")

    # ── Filtre de dates ───────────────────────────────────────
    st.markdown("### 📅 Filtre de dates")
    _df_dates = pd.read_csv(DATA_DIR / DATASET_FILE,
                            usecols=['date'], parse_dates=['date'])
    _date_min = _df_dates['date'].min().date()
    _date_max = _df_dates['date'].max().date()

    date_start = st.date_input(
        "Du", value=_date_max - timedelta(days=365),
        min_value=_date_min, max_value=_date_max,
        format=DATE_FMT,
    )
    date_end = st.date_input(
        "Au", value=_date_max,
        min_value=_date_min, max_value=_date_max,
        format=DATE_FMT,
    )
    if date_start > date_end:
        st.warning("Date début > date fin")
        date_start, date_end = date_end, date_start

    st.markdown("---")

    # ── Autres contrôles ─────────────────────────────────────
    top_n = st.slider("🔢 Nb d'actions (Top/Flop)", 5, 47, 15)

    auto_refresh = st.checkbox("🔄 Auto-refresh (5 min)", value=False)
    if st.button("🔄 Actualiser maintenant"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption(f"MàJ : {datetime.now().strftime('%H:%M:%S')}")
    st.caption(f"Période : {date_start.strftime('%d/%m/%Y')} → {date_end.strftime('%d/%m/%Y')}")


# ─── CHARGEMENT ──────────────────────────────────────────────
bundles                       = load_bundles()
df_brvm, top5, flop5, market_info, last_update = scrape_brvm()
predictions, last_obs         = compute_predictions(bundles)


# ═══════════════════════════════════════════════════════════════
#  PAGE 1 — MARCHÉ EN DIRECT
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Marché en Direct":

    st.title("🏠 Marché BRVM — Temps Réel")
    st.caption(f"Données actualisées à : {last_update.strftime('%d/%m/%Y %H:%M:%S')} | Source : brvm.org")

    # ── Activité marché ───────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    nb_hausse = len(df_brvm[df_brvm['variation'] > 0]) if not df_brvm.empty else 0
    nb_baisse = len(df_brvm[df_brvm['variation'] < 0]) if not df_brvm.empty else 0
    nb_stable = len(df_brvm[df_brvm['variation'] == 0]) if not df_brvm.empty else 0
    vol_total = df_brvm['volume'].sum() if not df_brvm.empty else 0

    col1.metric("📈 En Hausse", nb_hausse, delta=f"/{len(df_brvm)} actions")
    col2.metric("📉 En Baisse", nb_baisse)
    col3.metric("➡️ Stable", nb_stable)
    col4.metric("📦 Volume total", f"{vol_total:,}")

    st.markdown("---")

    # ── Top 5 / Flop 5 ───────────────────────────────────────
    col_top, col_flop = st.columns(2)

    with col_top:
        st.markdown("### 🟢 TOP 5 du jour")
        if top5:
            for i, item in enumerate(top5[:5]):
                col_a, col_b, col_c = st.columns([2, 2, 1])
                col_a.markdown(f"**{item['symbol']}**")
                col_b.markdown(f"{item['cours']:,.0f} FCFA")
                col_c.markdown(f"<span class='hausse'>+{item['var']:.2f}%</span>",
                               unsafe_allow_html=True)
        else:
            st.info("Données non disponibles")

    with col_flop:
        st.markdown("### 🔴 FLOP 5 du jour")
        if flop5:
            for i, item in enumerate(flop5[:5]):
                col_a, col_b, col_c = st.columns([2, 2, 1])
                col_a.markdown(f"**{item['symbol']}**")
                col_b.markdown(f"{item['cours']:,.0f} FCFA")
                col_c.markdown(f"<span class='baisse'>{item['var']:.2f}%</span>",
                               unsafe_allow_html=True)
        else:
            st.info("Données non disponibles")

    st.markdown("---")

    # ── Tableau complet ───────────────────────────────────────
    st.markdown("### 📋 Toutes les Actions")

    if not df_brvm.empty:
        # Filtre secteur
        search = st.text_input("🔍 Rechercher une action", "")
        df_display = df_brvm.copy()
        if search:
            df_display = df_display[
                df_display['symbol'].str.contains(search.upper()) |
                df_display['nom'].str.contains(search, case=False)
            ]

        def color_variation(val):
            if val > 0:   return 'color: #00d4aa; font-weight: bold'
            elif val < 0: return 'color: #ff4b4b; font-weight: bold'
            return 'color: #ffa500'

        df_styled = df_display[['symbol','nom','volume','cours_veille','cours_close','variation']].copy()
        df_styled.columns = ['Symbole', 'Nom', 'Volume', 'Cours Veille', 'Cours Clôture', 'Variation %']

        st.dataframe(
            df_styled.style.applymap(color_variation, subset=['Variation %']),
            use_container_width=True,
            height=500,
        )

    # ── Graphique variations ──────────────────────────────────
    if not df_brvm.empty:
        st.markdown("### 📊 Variations du jour")
        df_chart = df_brvm[df_brvm['variation'] != 0].sort_values('variation', ascending=True)
        colors = ['#00d4aa' if v > 0 else '#ff4b4b' for v in df_chart['variation']]
        fig = go.Figure(go.Bar(
            x=df_chart['variation'],
            y=df_chart['symbol'],
            orientation='h',
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in df_chart['variation']],
            textposition='outside',
        ))
        fig.update_layout(
            template='plotly_dark',
            height=600,
            xaxis_title="Variation (%)",
            yaxis_title="Action",
            showlegend=False,
            margin=dict(l=60, r=80, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  PAGE 2 — PREDICTIONS ML
# ═══════════════════════════════════════════════════════════════
elif page == "🤖 Prédictions ML":

    horizon = horizon_global
    cfg     = HORIZON_CONFIG[horizon]

    if not predictions:
        st.error("Aucun bundle chargé. Vérifiez models/")
        st.stop()

    # ── Données disponibles ───────────────────────────────────
    d_max_data  = load_full_features()['date'].max().date()
    d_max_pick  = d_max_data + timedelta(days=730)

    # ══════════════════════════════════════════════════════════
    # SÉLECTEUR DE PÉRIODE
    # ══════════════════════════════════════════════════════════
    st.markdown("## 📅 Période de prédiction")

    col_d1, col_d2, col_auto, col_hint = st.columns([1, 1, 1, 2])
    with col_d1:
        p_start = st.date_input(
            "Du (date de départ)",
            value=d_max_data,
            min_value=pd.Timestamp('2000-01-01').date(),
            max_value=d_max_pick,
            format=DATE_FMT,
            key="period_start",
        )
    with col_auto:
        auto_end = st.toggle("Date fin auto", value=True, help=f"Calcule automatiquement la date de fin = début + {cfg['days']} jours (horizon {cfg['label']})")

    p_end_auto = min(p_start + timedelta(days=cfg['days']), d_max_pick)
    with col_d2:
        if auto_end:
            p_end = p_end_auto
            st.date_input(
                "Au (calculée auto)",
                value=p_end,
                disabled=True,
                format=DATE_FMT,
                key="period_end_display",
            )
        else:
            p_end = st.date_input(
                "Au (personnalisée)",
                value=p_end_auto,
                min_value=pd.Timestamp('2000-01-01').date(),
                max_value=d_max_pick,
                format=DATE_FMT,
                key="period_end",
            )

    if p_start >= p_end:
        st.error("La date de fin doit être après la date de début.")
        st.stop()

    nb_jours    = (p_end - p_start).days
    is_future   = p_end > d_max_data
    is_backtest = p_end <= d_max_data

    with col_hint:
        if is_backtest:
            st.warning(
                f"**Backtest** — période passée ({nb_jours}j)\n\n"
                f"Features calculées au **{(p_start - timedelta(days=1)).strftime('%d/%m/%Y')}** "
                f"→ prédiction pour le **{p_end.strftime('%d/%m/%Y')}**\n\n"
                f"Résultats réels affichés pour validation."
            )
        else:
            data_date = d_max_data if p_start <= d_max_data else datetime.now().date()
            st.success(
                f"**Prédiction future** — {nb_jours} jours\n\n"
                f"Features calculées au **{data_date.strftime('%d/%m/%Y')}** "
                f"→ prédiction pour le **{p_end.strftime('%d/%m/%Y')}**"
                + (" (prix live brvm.org)" if not df_brvm.empty and p_start > d_max_data else "")
            )

    st.markdown("---")

    # ── Calcul des prédictions ────────────────────────────────
    with st.spinner("Calcul des prédictions ML en cours..."):
        live_data = df_brvm if (not df_brvm.empty and p_start > d_max_data) else None
        active_preds, actual_returns = predict_for_period(
            bundles, p_start, p_end, live_data
        )

    if horizon not in active_preds:
        st.warning(f"Données insuffisantes pour le modèle {horizon} sur cette période.")
        st.stop()

    df_pred = active_preds[horizon].copy()
    bundle  = bundles[horizon]
    ev      = bundle.get('evaluation', {})
    wf      = ev.get('walk_forward', {})

    # Ajouter les retours réels si backtest
    if actual_returns:
        df_pred['retour_reel'] = df_pred['symbol'].map(actual_returns)
        df_pred['verdict'] = df_pred.apply(
            lambda r: ('✅' if (r['decision'] == 'HAUSSE' and r.get('retour_reel', 0) > 0)
                      else ('✅' if (r['decision'] == 'BAISSE' and r.get('retour_reel', 0) < 0)
                      else ('❌' if r['decision'] in ['HAUSSE', 'BAISSE'] else '~'))),
            axis=1
        )

    # ── Métriques résumé ─────────────────────────────────────
    bundle  = bundles[horizon]
    wf      = bundle.get('evaluation', {}).get('walk_forward', {})
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("⚡ Horizon",        cfg['label'])
    col2.metric("📅 Du",             p_start.strftime('%d/%m/%Y'))
    col3.metric("📅 Au",             p_end.strftime('%d/%m/%Y'))
    col4.metric("📐 WF Spearman",    f"{wf.get('spearman_mean', 0):.4f}")
    if actual_returns and 'verdict' in df_pred.columns:
        signals = df_pred[df_pred['decision'].isin(['HAUSSE','BAISSE'])]
        taux_ok = (signals['verdict'] == '✅').mean() * 100 if len(signals) > 0 else 0
        col5.metric("🎯 Précision backtest", f"{taux_ok:.0f}%",
                    delta=f"{taux_ok-50:+.0f}% vs aléatoire")
    else:
        col5.metric("✅ % Périodes +", f"{wf.get('pct_mois_positif', 0):.1f}%")

    st.markdown("---")

    # ── Tableaux TOP / FLOP ───────────────────────────────────
    def color_decision(val):
        if val == 'HAUSSE': return 'color: #00d4aa; font-weight: bold'
        if val == 'BAISSE': return 'color: #ff4b4b; font-weight: bold'
        return 'color: #ffa500'

    base_cols    = ['symbol', 'secteur', 'close_price', 'prob_hausse', 'score_alpha', 'score', 'decision', 'liquide']
    display_cols = ['Symbole', 'Secteur', 'Cours FCFA', 'Proba Hausse %', 'Score alpha %', 'Score', 'Signal', 'Liquide']
    if actual_returns and 'retour_reel' in df_pred.columns:
        base_cols    += ['retour_reel', 'verdict']
        display_cols += ['Réel%', 'Verdict']

    st.markdown(
        "> **Proba Hausse %** = probabilité de hausse (XGBClassifier) &nbsp;|&nbsp; "
        "**Score alpha %** = rang prédit vs marché centré sur 0 : +20% = top tiers, -20% = bas tiers (XGBRegressor) &nbsp;|&nbsp; "
        "**Score** = combinaison des deux (60% reg + 40% clf)"
    )
    st.markdown("")

    col_top, col_flop = st.columns(2)

    with col_top:
        st.markdown(f"### 🟢 TOP {top_n} — HAUSSE prédite")
        top_df = df_pred.head(top_n)[base_cols].copy()
        top_df.columns = display_cols
        top_df['Proba Hausse %']  = top_df['Proba Hausse %'].round(1)
        top_df['Score alpha %']   = top_df['Score alpha %'].apply(lambda x: f"{x:+.1f}%")
        top_df['Score']            = top_df['Score'].round(3)
        top_df['Liquide']          = top_df['Liquide'].apply(lambda x: '✅' if x else '⚠️')
        if 'Réel%' in top_df.columns:
            top_df['Réel%'] = top_df['Réel%'].apply(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"
            )
        top_df.index = range(1, len(top_df) + 1)
        st.dataframe(
            top_df.style.applymap(color_decision, subset=['Signal']),
            use_container_width=True,
        )

    with col_flop:
        st.markdown(f"### 🔴 FLOP — BAISSE prédite")
        flop_df = df_pred.tail(top_n).sort_values('score')[base_cols].copy()
        flop_df.columns = display_cols
        flop_df['Proba Hausse %'] = flop_df['Proba Hausse %'].round(1)
        flop_df['Score alpha %']  = flop_df['Score alpha %'].apply(lambda x: f"{x:+.1f}%")
        flop_df['Score']            = flop_df['Score'].round(3)
        flop_df['Liquide']          = flop_df['Liquide'].apply(lambda x: '✅' if x else '⚠️')
        if 'Réel%' in flop_df.columns:
            flop_df['Réel%'] = flop_df['Réel%'].apply(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"
            )
        flop_df.index = range(1, len(flop_df) + 1)
        st.dataframe(
            flop_df.style.applymap(color_decision, subset=['Signal']),
            use_container_width=True,
        )

    st.markdown("---")

    # ── Graphique probabilités ────────────────────────────────
    st.markdown(f"### 📊 Probabilités de hausse — {cfg['label']} · {p_start.strftime('%d/%m/%y')} → {p_end.strftime('%d/%m/%y')}")

    df_chart = df_pred[['symbol', 'prob_hausse', 'decision']].copy()
    if actual_returns and 'retour_reel' in df_pred.columns:
        df_chart['retour_reel'] = df_pred['retour_reel']

    colors_map = {'HAUSSE': '#00d4aa', 'NEUTRE': '#ffa500', 'BAISSE': '#ff4b4b'}
    fig = go.Figure()
    for dec, color in colors_map.items():
        sub = df_chart[df_chart['decision'] == dec]
        hover = (
            [f"{s}: {p:.1f}% · Réel: {r:+.2f}%"
             for s, p, r in zip(sub['symbol'], sub['prob_hausse'], sub.get('retour_reel', [0]*len(sub)))]
            if 'retour_reel' in sub.columns else
            [f"{s}: {p:.1f}%" for s, p in zip(sub['symbol'], sub['prob_hausse'])]
        )
        fig.add_trace(go.Bar(
            x=sub['symbol'], y=sub['prob_hausse'],
            name=dec, marker_color=color,
            text=[f"{v:.0f}%" for v in sub['prob_hausse']],
            textposition='outside',
            hovertext=hover, hoverinfo='text',
        ))

    fig.add_hline(y=55, line_dash="dash", line_color="#00d4aa", annotation_text="Seuil HAUSSE")
    fig.add_hline(y=45, line_dash="dash", line_color="#ff4b4b", annotation_text="Seuil BAISSE")
    fig.add_hline(y=50, line_dash="dot",  line_color="gray")
    fig.update_layout(
        template='plotly_dark', height=420,
        xaxis_title="Action", yaxis_title="P(hausse) %",
        yaxis=dict(range=[25, 85]),
        barmode='overlay', legend=dict(orientation='h', y=1.1),
        margin=dict(l=40, r=40, t=50, b=60),
        title=f"Horizon {cfg['label']} · {p_start.strftime('%d/%m/%Y')} → {p_end.strftime('%d/%m/%Y')}",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Scatter prédiction vs réalité (backtest uniquement) ───
    if actual_returns and 'retour_reel' in df_pred.columns:
        st.markdown("### 🎯 Prédiction vs Réalité (backtest)")
        df_sc = df_pred.dropna(subset=['retour_reel']).copy()
        fig_sc = go.Figure()
        for dec, color in colors_map.items():
            sub = df_sc[df_sc['decision'] == dec]
            fig_sc.add_trace(go.Scatter(
                x=sub['prob_hausse'], y=sub['retour_reel'],
                mode='markers+text',
                text=sub['symbol'], textposition='top center',
                marker=dict(size=11, color=color),
                name=dec,
            ))
        fig_sc.add_vline(x=55, line_dash='dash', line_color='#00d4aa')
        fig_sc.add_vline(x=45, line_dash='dash', line_color='#ff4b4b')
        fig_sc.add_hline(y=0, line_color='gray')
        fig_sc.update_layout(
            template='plotly_dark', height=420,
            xaxis_title='P(hausse) ML %', yaxis_title='Retour réel %',
            title=f"ML prédit → réalité sur {p_start.strftime('%d/%m/%Y')} → {p_end.strftime('%d/%m/%Y')}",
        )
        st.plotly_chart(fig_sc, use_container_width=True)
        st.caption("Zone idéale : points verts (HAUSSE) en haut à droite · points rouges (BAISSE) en bas à gauche")


# ═══════════════════════════════════════════════════════════════
#  PAGE 3 — ANALYSE PAR ACTION
# ═══════════════════════════════════════════════════════════════
elif page == "🔍 Analyse par Action":

    st.title("🔍 Analyse Détaillée — Une Action")

    all_symbols = sorted(last_obs['symbol'].unique().tolist())
    symbol = st.selectbox("Choisir une action", all_symbols, index=all_symbols.index('STAC') if 'STAC' in all_symbols else 0)

    # ── Prix actuel sur BRVM ──────────────────────────────────
    brvm_row = df_brvm[df_brvm['symbol'] == symbol] if not df_brvm.empty else pd.DataFrame()

    col1, col2, col3, col4 = st.columns(4)
    if not brvm_row.empty:
        row = brvm_row.iloc[0]
        col1.metric("Cours actuel (FCFA)", f"{row['cours_close']:,.0f}")
        col2.metric("Variation du jour",   f"{row['variation']:+.2f}%",
                    delta=f"{row['variation']:+.2f}%")
        col3.metric("Volume",              f"{int(row['volume']):,}")
        col4.metric("Cours veille",        f"{row['cours_veille']:,.0f}")
    else:
        col1.metric("Cours (dernier dataset)", f"{last_obs[last_obs['symbol']==symbol]['close_price'].values[0]:,.0f}" if symbol in last_obs['symbol'].values else "N/A")

    st.markdown("---")

    # ── Prédictions tous horizons ─────────────────────────────
    st.markdown(f"### 🤖 Prédictions ML — {symbol} (tous horizons)")

    pred_rows = []
    for h, df_p in predictions.items():
        row_p = df_p[df_p['symbol'] == symbol]
        if not row_p.empty:
            r = row_p.iloc[0]
            pred_rows.append({
                'Horizon': HORIZON_CONFIG[h]['label'],
                'Rang': int(r.name) + 1,
                'P(hausse)%': round(r['prob_hausse'], 1),
                'Score': round(r['score'], 3),
                'Signal': r['decision'],
            })

    if pred_rows:
        df_preds_all = pd.DataFrame(pred_rows)

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=df_preds_all['P(hausse)%'],
            theta=df_preds_all['Horizon'],
            fill='toself',
            fillcolor='rgba(0, 212, 170, 0.2)',
            line=dict(color='#00d4aa'),
            name='P(hausse)',
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[50]*len(df_preds_all),
            theta=df_preds_all['Horizon'],
            line=dict(color='gray', dash='dash'),
            name='Seuil (50%)',
        ))
        fig_radar.update_layout(
            template='plotly_dark',
            polar=dict(radialaxis=dict(visible=True, range=[30, 80])),
            height=400,
            title=f"Profil ML — {symbol}",
        )

        col_radar, col_table = st.columns([1, 1])
        with col_radar:
            st.plotly_chart(fig_radar, use_container_width=True)
        with col_table:
            def color_signal(val):
                if val == 'HAUSSE': return 'color: #00d4aa; font-weight: bold'
                if val == 'BAISSE': return 'color: #ff4b4b; font-weight: bold'
                return 'color: #ffa500'
            st.dataframe(
                df_preds_all.style.applymap(color_signal, subset=['Signal']),
                use_container_width=True,
            )

    # ── Historique prix ───────────────────────────────────────
    st.markdown(f"### 📈 Historique de prix — {symbol}")

    df_hist = pd.read_csv(DATA_DIR / DATASET_FILE, parse_dates=['date'])
    df_sym  = (df_hist[df_hist['symbol'] == symbol]
               .sort_values('date')
               .query("date >= @date_start and date <= @date_end"))

    if df_sym.empty:
        st.info("Aucune donnée dans la période sélectionnée.")
    else:
        st.caption(f"{len(df_sym)} séances · "
                   f"{df_sym['date'].min().strftime('%d/%m/%Y')} → "
                   f"{df_sym['date'].max().strftime('%d/%m/%Y')}")

        fig_price = go.Figure()
        fig_price.add_trace(go.Candlestick(
            x=df_sym['date'],
            open=df_sym['open'],
            high=df_sym['high'],
            low=df_sym['low'],
            close=df_sym['close_price'],
            name='OHLC',
            increasing_line_color='#00d4aa',
            decreasing_line_color='#ff4b4b',
        ))
        ema20 = df_sym['close_price'].ewm(span=20).mean()
        fig_price.add_trace(go.Scatter(
            x=df_sym['date'], y=ema20,
            line=dict(color='#ffa500', width=1.5),
            name='EMA 20',
        ))
        fig_price.update_layout(
            template='plotly_dark',
            height=420,
            xaxis_rangeslider_visible=False,
            title=f"{symbol} · {date_start.strftime('%d/%m/%Y')} → {date_end.strftime('%d/%m/%Y')}",
        )
        st.plotly_chart(fig_price, use_container_width=True)

        # Volume
        fig_vol = go.Figure(go.Bar(
            x=df_sym['date'],
            y=df_sym['volume'],
            marker_color=['#00d4aa' if c >= o else '#ff4b4b'
                         for c, o in zip(df_sym['close_price'], df_sym['open'])],
            name='Volume',
        ))
        fig_vol.update_layout(
            template='plotly_dark',
            height=180,
            title="Volume",
            margin=dict(t=30, b=20),
        )
        st.plotly_chart(fig_vol, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  PAGE 4 — PERFORMANCE MODÈLE
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Performance Modèle":

    st.title("📊 Performance des Modèles ML")

    # ── Tableau récapitulatif ─────────────────────────────────
    st.markdown("### Métriques Walk-Forward (validation historique)")

    rows_metrics = []
    for h, b in bundles.items():
        ev = b.get('evaluation', {})
        ts = ev.get('test_set', {})
        wf = ev.get('walk_forward', {})
        wf_vals = list(wf.values())
        rows_metrics.append({
            'Horizon':       HORIZON_CONFIG[h]['label'],
            'WF Spearman':   round(wf.get('spearman_mean', 0), 4),
            'WF Std':        round(wf.get('spearman_std', 0), 4),
            '% Positifs':    f"{wf.get('pct_mois_positif', 0):.1f}%",
            'N Splits':      wf.get('n_splits', '?'),
            'Test Spearman': round(ts.get('spearman', 0), 4),
            'AUC-ROC':       round(ts.get('auc_roc', 0), 4),
            'Accuracy':      f"{ts.get('accuracy', 0)*100:.1f}%",
        })

    df_metrics = pd.DataFrame(rows_metrics)

    def color_spearman(val):
        if isinstance(val, float):
            if val >= 0.20: return 'color: #00d4aa; font-weight: bold'
            if val >= 0.10: return 'color: #ffa500'
            if val > 0:     return 'color: white'
        return ''

    st.dataframe(
        df_metrics.style.applymap(color_spearman, subset=['WF Spearman','Test Spearman']),
        use_container_width=True,
    )

    st.markdown("---")

    # ── Graphique WF Spearman ─────────────────────────────────
    st.markdown("### WF Spearman par horizon")
    fig_wf = go.Figure()
    for i, row in df_metrics.iterrows():
        h = list(HORIZON_CONFIG.keys())[i]
        spearman = row['WF Spearman']
        fig_wf.add_trace(go.Bar(
            x=[row['Horizon']],
            y=[spearman],
            marker_color=HORIZON_CONFIG[h]['color'],
            text=[f"{spearman:.4f}"],
            textposition='outside',
            name=row['Horizon'],
        ))
    fig_wf.add_hline(y=0.10, line_dash="dash", line_color="gray",
                     annotation_text="Seuil significatif (0.10)")
    fig_wf.update_layout(
        template   = 'plotly_dark',
        height     = 400,
        yaxis_title= 'WF Spearman',
        showlegend = False,
        title      = "Walk-Forward Spearman — Plus c'est haut, meilleur est le modèle",
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    # ── Validation en direct ──────────────────────────────────
    st.markdown("### 🎯 Validation en direct — Prédiction vs Marché aujourd'hui")
    if not df_brvm.empty and predictions:
        st.info("Comparaison entre les prédictions ML et les variations observées aujourd'hui sur la BRVM")

        h_valid = horizon_global

        df_v = predictions[h_valid][['symbol','decision','prob_hausse','score']].merge(
            df_brvm[['symbol','variation']], on='symbol', how='inner'
        )
        df_v['correct'] = (
            ((df_v['decision']=='HAUSSE') & (df_v['variation']>0)) |
            ((df_v['decision']=='BAISSE') & (df_v['variation']<0))
        )
        df_signal = df_v[df_v['decision'].isin(['HAUSSE','BAISSE'])]
        taux = df_signal['correct'].mean()*100 if len(df_signal)>0 else 0

        col1, col2, col3 = st.columns(3)
        col1.metric("Signaux forts (HAUSSE/BAISSE)", len(df_signal))
        col2.metric("Corrects aujourd'hui", int(df_signal['correct'].sum()))
        col3.metric("Taux de réussite", f"{taux:.1f}%",
                    delta="vs 50% aléatoire" if taux > 50 else None)

        fig_scatter = go.Figure()
        colors_dec  = {'HAUSSE':'#00d4aa','NEUTRE':'#ffa500','BAISSE':'#ff4b4b'}
        for dec in ['HAUSSE','NEUTRE','BAISSE']:
            sub = df_v[df_v['decision']==dec]
            fig_scatter.add_trace(go.Scatter(
                x=sub['prob_hausse'], y=sub['variation'],
                mode='markers+text',
                text=sub['symbol'],
                textposition='top center',
                marker=dict(size=10, color=colors_dec[dec]),
                name=dec,
            ))
        fig_scatter.add_vline(x=55, line_dash='dash', line_color='#00d4aa')
        fig_scatter.add_vline(x=45, line_dash='dash', line_color='#ff4b4b')
        fig_scatter.add_hline(y=0,  line_dash='solid', line_color='gray')
        fig_scatter.update_layout(
            template   = 'plotly_dark',
            height     = 450,
            xaxis_title= 'Probabilité hausse ML (%)',
            yaxis_title= 'Variation réelle du jour (%)',
            title      = f"ML vs Marché — {HORIZON_CONFIG[h_valid]['label']}",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption("Zone verte droite = ML dit HAUSSE → devrait être en haut du graphique")


# ─── AUTO REFRESH ─────────────────────────────────────────────
if auto_refresh:
    time.sleep(300)
    st.cache_data.clear()
    st.rerun()
