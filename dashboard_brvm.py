"""
Dashboard Streamlit — BRVM Palmarès Prédictif (v2)
===================================================
Lancement :
  streamlit run dashboard_brvm.py
"""

import sys, json, io, warnings, glob
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import streamlit as st

warnings.filterwarnings('ignore')

# ── Config page ──────────────────────────────────────────────
st.set_page_config(
    page_title = 'BRVM — Palmarès ML',
    page_icon  = '📈',
    layout     = 'wide',
    initial_sidebar_state = 'expanded',
)

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / 'models'

LABELS = {
    'target_3j':   '3 Jours',
    'target_1sem': '1 Semaine',
    'target_1m':   '1 Mois',
    'target_3m':   '3 Mois',
    'target_6m':   '6 Mois',
    'target_12m':  '12 Mois',
}
HORIZONS_DAYS = {
    'target_3j':3,'target_1sem':7,'target_1m':30,
    'target_3m':90,'target_6m':180,'target_12m':365,
}
LONG_TERM   = ['target_3m','target_6m','target_12m']
RANK_COLORS = ['#FFD700','#C0C0C0','#CD7F32']

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background: #0E1117; }
  .metric-card {
      background: #1E2130; border-radius: 10px;
      padding: 16px; text-align: center;
      border: 1px solid #2D3250;
  }
  .metric-val { font-size: 2rem; font-weight: 700; color: #4FC3F7; }
  .metric-lbl { font-size: 0.85rem; color: #9E9E9E; margin-top: 4px; }
  .badge-signal {
      display:inline-block; padding:2px 8px; border-radius:12px;
      font-size:0.75rem; font-weight:700; margin-left:6px;
  }
  .badge-fort   { background:#1B5E20; color:#A5D6A7; }
  .badge-moyen  { background:#E65100; color:#FFE0B2; }
  .badge-faible { background:#311B92; color:#CE93D8; }
  .alert-fort  { border-left: 4px solid #4CAF50 !important; }
  .alert-moyen { border-left: 4px solid #FF9800 !important; }
  .pred-card {
      background:#1E2130; border-radius:10px; padding:14px;
      margin-bottom:10px;
  }
  .stDataFrame { border-radius: 8px; }
  div[data-testid="stSidebarContent"] { background: #151726; }
</style>
""", unsafe_allow_html=True)

# ── Chargement modèles (cache) ────────────────────────────────
@st.cache_resource(show_spinner='Chargement des modèles...')
def load_models():
    meta_path = MODELS_DIR / 'metadata_latest.json'
    if not meta_path.exists():
        return None, None, None, None, None
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    models_reg, models_clf, prophet_res, selected = {}, {}, {}, {}
    bundles = sorted(MODELS_DIR.glob('bundle_target_*.joblib'))
    if bundles:
        for bp in bundles:
            b = joblib.load(bp)
            tgt = b['horizon']
            models_reg[tgt] = b['reg']
            models_clf[tgt] = b['clf']
            selected[tgt]   = b['features']
            if b.get('prophet'):
                prophet_res[tgt] = b['prophet']
    else:
        selected = meta['selected_feats']
        for tgt in meta['horizons']:
            rp = MODELS_DIR / f'xgb_reg_{tgt}.joblib'
            cp = MODELS_DIR / f'xgb_clf_{tgt}.joblib'
            if rp.exists() and cp.exists():
                models_reg[tgt] = joblib.load(rp)
                models_clf[tgt] = joblib.load(cp)
        for tgt in meta.get('long_term', []):
            pp = MODELS_DIR / f'prophet_{tgt}.joblib'
            if pp.exists():
                prophet_res[tgt] = joblib.load(pp)
    return meta, models_reg, models_clf, prophet_res, selected

META, MODELS_REG, MODELS_CLF, PROPHET_RES, SELECTED = load_models()

# ── Feature Engineering ───────────────────────────────────────
def compute_rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def engineer_features_single(df):
    g = df.copy()
    p, v = g['close_price'], g['volume']
    for w in [1,3,5,10,20]: g[f'lr_{w}d'] = np.log(p/p.shift(w))
    for w in [3,5,10,20,60]: g[f'mom_{w}d'] = p.pct_change(w)
    for w in [5,10,20,60]:   g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()
    g['vol_ratio_5_20']  = g['vol_5d']  / (g['vol_20d']  + 1e-9)
    g['vol_ratio_10_60'] = g['vol_10d'] / (g['vol_60d']  + 1e-9)
    g['atr_14'] = g['lr_1d'].abs().rolling(14).mean()
    g['atr_28'] = g['lr_1d'].abs().rolling(28).mean()
    g['rsi_7']  = compute_rsi(p, 7)
    g['rsi_14'] = compute_rsi(p, 14)
    g['rsi_21'] = compute_rsi(p, 21)
    g['rsi_zscore'] = ((g['rsi_14']-g['rsi_14'].rolling(60).mean())
                       /(g['rsi_14'].rolling(60).std()+1e-9))
    ema10=p.ewm(span=10,adjust=False).mean()
    ema20=p.ewm(span=20,adjust=False).mean()
    ema50=p.ewm(span=50,adjust=False).mean()
    g['price_vs_ema10']=p/(ema10+1e-9)-1
    g['price_vs_ema20']=p/(ema20+1e-9)-1
    g['price_vs_ema50']=p/(ema50+1e-9)-1
    g['ema10_vs_ema50']=ema10/(ema50+1e-9)-1
    sma20=p.rolling(20).mean(); sma60=p.rolling(60).mean()
    g['price_vs_sma20']=p/(sma20+1e-9)-1
    g['price_vs_sma60']=p/(sma60+1e-9)-1
    ema12=p.ewm(span=12,adjust=False).mean()
    ema26=p.ewm(span=26,adjust=False).mean()
    macd=ema12-ema26; sig=macd.ewm(span=9,adjust=False).mean()
    g['macd_hist']=macd-sig; g['macd_norm']=g['macd_hist']/(p+1e-9)
    rm60=p.rolling(60).mean(); rs60=p.rolling(60).std()
    g['zscore_60d']=(p-rm60)/(rs60+1e-9)
    v5=v.rolling(5).mean(); v20=v.rolling(20).mean()
    g['vol_ratio_5d']=v/(v5+1e-9); g['vol_ratio_20d']=v/(v20+1e-9)
    g['log_volume']=np.log1p(v); g['vol_pct_chg']=v.pct_change(1)
    g['vol_shock']=(v/(v20+1e-9)).clip(0,10)
    g['mom5_x_vol10']=g['mom_5d']*g['vol_10d']
    g['mom20_x_vol20']=g['mom_20d']*g['vol_20d']
    g['mom5_x_rsi14']=g['mom_5d']*(g['rsi_14']/100)
    g['past_var_7d']=g['past_variation_7d'] if 'past_variation_7d' in g.columns else 0.0
    return g

@st.cache_data(show_spinner='Chargement des données...')
def load_data(_cache_key=0):
    files = sorted(glob.glob(str(BASE_DIR / 'dataset_sgi_3d_*.csv')))
    if not files: return pd.DataFrame(), pd.DataFrame()
    df = pd.read_csv(files[-1])
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values(['symbol','date'], inplace=True)
    chunks = [engineer_features_single(g.copy()) for _, g in df.groupby('symbol')]
    feat_df = pd.concat(chunks).replace([np.inf,-np.inf], np.nan)
    last = feat_df.groupby('symbol').last().reset_index()
    return last, feat_df   # last_obs + full historique avec features

def build_palmares(feat_df, tgt, top_n=10, window_days=1):
    """
    window_days : nombre de jours récents à moyenner (1 = dernière date uniquement).
    Ex: window_days=4 moyenne les scores sur les 4 dernières dates disponibles.
    """
    if tgt not in MODELS_REG: return pd.DataFrame()
    feats = SELECTED[tgt]
    avail = [f for f in feats if f in feat_df.columns]

    # Sélectionner les N dernières dates disponibles
    all_dates = sorted(feat_df['date'].dropna().unique())
    selected_dates = all_dates[-window_days:]

    subset = feat_df[feat_df['date'].isin(selected_dates)].copy()
    subset = subset[['symbol','date'] + avail].dropna()
    if subset.empty: return pd.DataFrame()

    # Prédire pour chaque date
    scores_by_date = []
    for dt, grp in subset.groupby('date'):
        grp = grp.copy()
        X = grp[avail].values
        grp['pred_rend_%']   = MODELS_REG[tgt].predict(X)
        grp['prob_hausse_%'] = MODELS_CLF[tgt].predict_proba(X)[:,1]*100
        grp['score']         = (grp['pred_rend_%'].rank(pct=True)*0.60 +
                                 grp['prob_hausse_%'].rank(pct=True)*0.40)
        scores_by_date.append(grp[['symbol','pred_rend_%','prob_hausse_%','score']])

    # Moyenner sur la fenêtre
    combined = pd.concat(scores_by_date)
    df_l = (combined.groupby('symbol')
                    .agg({'pred_rend_%':'mean','prob_hausse_%':'mean','score':'mean'})
                    .reset_index())
    # Recalculer le score final sur les moyennes
    df_l['score'] = (df_l['pred_rend_%'].rank(pct=True)*0.60 +
                     df_l['prob_hausse_%'].rank(pct=True)*0.40)

    # Ajouter les dates utilisées comme info
    df_l.attrs['dates_used'] = [str(d)[:10] for d in selected_dates]

    if tgt in LONG_TERM and tgt in PROPHET_RES:
        pf = pd.DataFrame([{'symbol':s,'prophet_%':v.get('pred_rend_prophet')}
                            for s,v in PROPHET_RES[tgt].items()])
        df_l = df_l.merge(pf, on='symbol', how='left')
    return df_l.sort_values('score', ascending=False).head(top_n).reset_index(drop=True)

def signal_label(prob):
    if prob >= 70: return '🟢 FORT'
    if prob >= 55: return '🟡 MOYEN'
    return '🔴 FAIBLE'

# ── Export direct (sans API) ──────────────────────────────────
def export_excel_direct(all_palms, meta):
    """Génère un Excel en mémoire sans passer par l'API."""
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from io import BytesIO

    wb = Workbook()
    wb.remove(wb.active)

    GOLD   = PatternFill('solid', fgColor='FFD700')
    SILVER = PatternFill('solid', fgColor='C0C0C0')
    BRONZE = PatternFill('solid', fgColor='CD7F32')
    HEADER = PatternFill('solid', fgColor='1E3A5F')
    GREEN  = PatternFill('solid', fgColor='C8E6C9')
    RED    = PatternFill('solid', fgColor='FFCDD2')
    hdr_ft = Font(bold=True, color='FFFFFF')
    center = Alignment(horizontal='center', vertical='center')
    thin   = Border(bottom=Side(style='thin', color='DDDDDD'))

    for tgt, df in all_palms.items():
        if df.empty: continue
        ws = wb.create_sheet(LABELS.get(tgt, tgt))
        cols = ['Rang','Symbole','Rend. Prédit %','Prob. Hausse %','Score','Signal']
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = HEADER; cell.font = hdr_ft; cell.alignment = center
        for i, row in df.iterrows():
            prob = row['prob_hausse_%']
            rend = row['pred_rend_%']
            rang = i + 1
            sig  = signal_label(prob)
            ws.append([rang, row['symbol'], round(rend,3),
                       round(prob,2), round(row['score'],4), sig])
            last_row = ws.max_row
            fill = GOLD if rang==1 else (SILVER if rang==2 else (BRONZE if rang==3 else None))
            if fill:
                ws.cell(last_row,1).fill = fill
                ws.cell(last_row,2).fill = fill
            ws.cell(last_row,3).fill = (GREEN if rend >= 0 else RED)
            for c in range(1, 7):
                ws.cell(last_row,c).alignment = center
                ws.cell(last_row,c).border = thin
        for i, col in enumerate(cols,1):
            ws.column_dimensions[get_column_letter(i)].width = [6,14,16,16,10,12][i-1]

    # Onglet métriques
    ws_m = wb.create_sheet('Métriques')
    ws_m.append(['Horizon','Spearman ρ','Accuracy'])
    for cell in ws_m[1]:
        cell.fill = HEADER; cell.font = hdr_ft; cell.alignment = center
    for tgt, vals in meta.get('evaluation',{}).items():
        ws_m.append([LABELS.get(tgt,tgt),
                     round(vals.get('spearman',0),4),
                     f"{vals.get('accuracy',0)*100:.2f}%"])
    for i in [1,2,3]:
        ws_m.column_dimensions[get_column_letter(i)].width = 16

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('## 📈 BRVM Palmarès ML')
    st.markdown('---')

    if META:
        st.success(f"✅ Modèle **{META.get('version')}** chargé")
        st.caption(f"Entraîné le : {META.get('trained_at','')[:10]}")
        st.caption(f"Cutoff train : {META.get('cutoff_date')}")
        # Afficher quels horizons sont réellement chargés
        st.markdown('**Horizons chargés :**')
        for tgt, lbl in LABELS.items():
            ok = tgt in MODELS_REG
            st.caption(f"{'✅' if ok else '❌'} {lbl}")
    else:
        st.error('Modèles non trouvés. Lancez run_brvm_v3.py')
        st.stop()

    st.markdown('---')
    top_n = st.slider('Top N actions', 5, 20, 10)
    mode  = st.radio('Mode', ['Palmarès', 'Analyse action', 'Convergence', 'Métriques'])
    st.markdown('---')

    if st.button('🔄 Rafraîchir les données', use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.caption(f"📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}")

# ── Chargement data ───────────────────────────────────────────
last_obs, feat_df = load_data()
if last_obs.empty:
    st.error('Aucun CSV trouvé. Vérifiez que dataset_sgi_3d_*.csv est présent.')
    st.stop()

# ══════════════════════════════════════════════════════════════
# MODE : PALMARES
# ══════════════════════════════════════════════════════════════
if mode == 'Palmarès':
    st.title('📊 BRVM — Palmarès Prédictif')
    st.caption(f"Mise à jour : {datetime.now().strftime('%d/%m/%Y %H:%M')}")

    # ── KPIs
    c1, c2, c3, c4 = st.columns(4)
    ev3  = META.get('evaluation',{}).get('target_3j',{})
    ev6m = META.get('evaluation',{}).get('target_6m',{})
    for col, val, lbl in [
        (c1, last_obs['symbol'].nunique(), 'Actions analysées'),
        (c2, len(MODELS_REG), 'Horizons couverts'),
        (c3, f"{ev3.get('accuracy',0)*100:.1f}%", 'Accuracy 3j'),
        (c4, f"{ev6m.get('spearman',0):.3f}", 'Spearman 6m'),
    ]:
        col.markdown(
            f'<div class="metric-card"><div class="metric-val">{val}</div>'
            f'<div class="metric-lbl">{lbl}</div></div>',
            unsafe_allow_html=True)

    st.markdown('---')

    # ── Sélecteur horizon (uniquement les modèles réellement chargés)
    available = [tgt for tgt in LABELS if tgt in MODELS_REG]
    if not available:
        st.error('Aucun modèle chargé. Vérifiez le dossier models/.')
        st.stop()
    h_col, f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1.5, 1.5])
    with h_col:
        horizon_choice = st.selectbox(
            'Horizon', available, format_func=lambda x: LABELS[x])
    with f_col1:
        min_prob = st.slider('Prob. hausse min (%)', 0, 90, 0, step=5)
    with f_col2:
        min_rend = st.number_input('Rend. prédit min (%)', value=0.0, step=0.5, format='%.1f')
    with f_col3:
        search_sym = st.text_input('🔍 Filtrer symbole', '').upper()

    # Fenêtre de stabilité : moyenner les prédictions sur N jours récents
    all_dates = sorted(feat_df['date'].dropna().unique())
    max_win   = min(7, len(all_dates))
    w_col1, w_col2 = st.columns([2, 3])
    with w_col1:
        window_days = st.slider('Fenêtre de prédiction (jours)', 1, max_win, min(4, max_win),
                                help='Moyenne des prédictions sur les N dernières dates. '
                                     'Réduit le bruit sur un marché peu liquide.')
    with w_col2:
        dates_used = [str(d)[:10] for d in all_dates[-window_days:]]
        st.caption(f"📅 Dates utilisées : **{' · '.join(dates_used)}**")

    palm = build_palmares(feat_df, horizon_choice, top_n=48, window_days=window_days)
    if palm.empty:
        st.warning('Pas de données pour cet horizon.')
    else:
        # Appliquer filtres
        mask = (palm['prob_hausse_%'] >= min_prob) & (palm['pred_rend_%'] >= min_rend)
        if search_sym:
            mask &= palm['symbol'].str.contains(search_sym, na=False)
        palm_f = palm[mask].head(top_n).reset_index(drop=True)

        if palm_f.empty:
            st.info('Aucune action ne correspond aux filtres.')
        else:
            # Alertes fort signal
            n_fort = (palm_f['prob_hausse_%'] >= 70).sum()
            if n_fort > 0:
                st.success(f"🟢 **{n_fort} action(s)** avec signal fort (prob. hausse ≥ 70%) dans ce top {len(palm_f)}")

            col_left, col_right = st.columns([1.3, 1])

            with col_left:
                st.subheader(f'🏆 Top {len(palm_f)} — {LABELS[horizon_choice]}')

                display = palm_f[['symbol','pred_rend_%','prob_hausse_%','score']].copy()
                display.insert(0, 'Rang', range(1, len(display)+1))
                display['Signal'] = display['prob_hausse_%'].apply(signal_label)
                display.columns = ['Rang','Symbole','Rend. %','Prob. Hausse %','Score','Signal']

                st.dataframe(
                    display.style
                    .format({'Rend. %': '{:+.2f}%',
                             'Prob. Hausse %': '{:.1f}%',
                             'Score': '{:.3f}'})
                    .background_gradient(subset=['Rend. %'], cmap='RdYlGn')
                    .background_gradient(subset=['Prob. Hausse %'], cmap='YlGn')
                    .background_gradient(subset=['Score'], cmap='Blues'),
                    use_container_width=True, height=420, hide_index=True,
                )

            with col_right:
                st.subheader('📊 Rendements prédits')
                fig, ax = plt.subplots(figsize=(7, max(4, len(palm_f)*0.45)))
                fig.patch.set_facecolor('#1E2130')
                ax.set_facecolor('#1E2130')
                vals   = palm_f['pred_rend_%'].values
                syms   = palm_f['symbol'].values
                probs  = palm_f['prob_hausse_%'].values
                colors = []
                for i, pr in enumerate(probs):
                    if i < 3:
                        colors.append(RANK_COLORS[i])
                    elif pr >= 70:
                        colors.append('#4CAF50')
                    elif pr >= 55:
                        colors.append('#FF9800')
                    else:
                        colors.append('#4C8BC5')
                bars = ax.barh(syms[::-1], vals[::-1], color=colors[::-1], edgecolor='none')
                for bar, val in zip(bars, vals[::-1]):
                    ax.text(bar.get_width() + abs(vals).max()*0.04,
                            bar.get_y()+bar.get_height()/2,
                            f'{val:+.2f}%', va='center', fontsize=8, color='white')
                ax.axvline(0, color='white', lw=0.8, alpha=0.4)
                ax.set_xlabel('Rendement Prédit (%)', color='white')
                ax.tick_params(colors='white')
                ax.spines[:].set_color('#2D3250')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Prophet expander pour horizons longs
            if horizon_choice in LONG_TERM and 'prophet_%' in palm_f.columns:
                with st.expander('🔭 Tendance Prophet (information uniquement — hors score)'):
                    p_d = palm_f[['symbol','prophet_%']].dropna()
                    p_d.columns = ['Symbole','Prophet Rend. %']
                    st.dataframe(
                        p_d.style.format({'Prophet Rend. %': '{:.2f}%'})
                        .background_gradient(cmap='RdYlGn'),
                        use_container_width=True, hide_index=True)
                    st.caption('Valeurs négatives fréquentes sur la BRVM (marché illiquide).')

    # ── Export direct
    st.markdown('---')
    st.subheader('📥 Télécharger le rapport')

    # Générer tous les palmarès pour l'export (même fenêtre que l'affichage)
    all_palms = {tgt: build_palmares(feat_df, tgt, top_n, window_days) for tgt in LABELS}

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        xlsx_data = export_excel_direct(all_palms, META)
        st.download_button(
            label='⬇️ Télécharger Excel',
            data=xlsx_data,
            file_name=f'palmares_brvm_{datetime.now().strftime("%Y%m%d_%H%M")}.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=True,
        )
    with col_e2:
        try:
            import requests as _req
            r = _req.get('http://localhost:8000/export/pdf', timeout=5)
            if r.status_code == 200:
                st.download_button(
                    label='⬇️ Télécharger PDF',
                    data=r.content,
                    file_name=f'palmares_brvm_{datetime.now().strftime("%Y%m%d_%H%M")}.pdf',
                    mime='application/pdf',
                    use_container_width=True,
                )
            else:
                st.button('⬇️ PDF (API requise)', disabled=True, use_container_width=True)
        except Exception:
            st.button('⬇️ PDF (API non connectée)', disabled=True, use_container_width=True)
            st.caption('Lance `uvicorn api_brvm:app --port 8000` pour activer le PDF')

# ══════════════════════════════════════════════════════════════
# MODE : ANALYSE ACTION
# ══════════════════════════════════════════════════════════════
elif mode == 'Analyse action':
    st.title('🔍 Analyse d\'une Action')

    symbols = sorted(last_obs['symbol'].dropna().unique().tolist())
    col_s1, col_s2 = st.columns([2,1])
    with col_s1:
        symbol = st.selectbox('Choisir une action', symbols)
    with col_s2:
        period = st.selectbox('Historique', ['3 mois','6 mois','1 an','2 ans'],index=2)

    period_days = {'3 mois':63,'6 mois':126,'1 an':252,'2 ans':504}[period]

    if symbol:
        row = last_obs[last_obs['symbol'] == symbol].iloc[0]

        # ── Cartes prédictions
        st.subheader(f'📋 Prédictions — {symbol}')
        cols = st.columns(3)
        for i, tgt in enumerate(MODELS_REG.keys()):
            feats = SELECTED[tgt]
            avail = [f for f in feats if f in row.index and pd.notna(row[f])]
            if len(avail) < len(feats) * 0.8:
                continue
            X    = row[[f for f in feats if f in row.index]].fillna(0).values.reshape(1,-1)
            pred = float(MODELS_REG[tgt].predict(X)[0])
            prob = float(MODELS_CLF[tgt].predict_proba(X)[0][1])*100
            color = '#4CAF50' if pred > 0 else '#F44336'
            sig   = signal_label(prob)
            with cols[i % 3]:
                st.markdown(f"""
                <div class="pred-card" style="border-left:4px solid {color}">
                  <div style="font-size:0.9rem;font-weight:700;color:#9E9E9E">{LABELS.get(tgt,tgt)}</div>
                  <div style="font-size:1.7rem;font-weight:700;color:{color}">{pred:+.2f}%</div>
                  <div style="font-size:0.82rem;color:#CFD8DC">
                    Prob. hausse : <b>{prob:.1f}%</b> &nbsp; {sig}
                  </div>
                </div>""", unsafe_allow_html=True)

        # ── Graphique prix + EMA + Volume
        sym_df = feat_df[feat_df['symbol']==symbol].sort_values('date').tail(period_days)
        if not sym_df.empty:
            st.subheader(f'📈 Prix & Indicateurs — {symbol}')

            p = sym_df['close_price']
            ema20 = p.ewm(span=20,adjust=False).mean()
            ema50 = p.ewm(span=50,adjust=False).mean()

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6),
                                           gridspec_kw={'height_ratios':[3,1]},
                                           sharex=True)
            fig.patch.set_facecolor('#1E2130')
            for ax in [ax1, ax2]:
                ax.set_facecolor('#1E2130')
                ax.tick_params(colors='white')
                ax.spines[:].set_color('#2D3250')

            # Prix + EMA
            ax1.plot(sym_df['date'], p, color='#4FC3F7', lw=1.8, label='Prix')
            ax1.plot(sym_df['date'], ema20, color='#FFA726', lw=1.2, ls='--', label='EMA20')
            ax1.plot(sym_df['date'], ema50, color='#EF5350', lw=1.2, ls='--', label='EMA50')
            ax1.fill_between(sym_df['date'], p, p.min(), alpha=0.08, color='#4FC3F7')
            ax1.set_ylabel('Prix (FCFA)', color='white')
            ax1.legend(facecolor='#1E2130', labelcolor='white', fontsize=8, loc='upper left')

            # Volume
            vol_colors = ['#4CAF50' if p.iloc[i] >= p.iloc[max(0,i-1)] else '#F44336'
                          for i in range(len(sym_df))]
            ax2.bar(sym_df['date'], sym_df['volume'], color=vol_colors, alpha=0.8, width=1)
            ax2.set_ylabel('Volume', color='white')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # RSI
            rsi = compute_rsi(p, 14)
            fig_r, ax_r = plt.subplots(figsize=(13, 2))
            fig_r.patch.set_facecolor('#1E2130')
            ax_r.set_facecolor('#1E2130')
            ax_r.plot(sym_df['date'], rsi, color='#CE93D8', lw=1.5)
            ax_r.axhline(70, color='#F44336', ls='--', lw=0.8, alpha=0.7)
            ax_r.axhline(30, color='#4CAF50', ls='--', lw=0.8, alpha=0.7)
            ax_r.fill_between(sym_df['date'], rsi, 50, where=rsi>=50,
                              alpha=0.15, color='#4CAF50')
            ax_r.fill_between(sym_df['date'], rsi, 50, where=rsi<50,
                              alpha=0.15, color='#F44336')
            ax_r.set_ylabel('RSI 14', color='white')
            ax_r.set_ylim(0, 100)
            ax_r.tick_params(colors='white')
            ax_r.spines[:].set_color('#2D3250')
            plt.tight_layout()
            st.pyplot(fig_r)
            plt.close()

        # Dernière valeur connue
        st.markdown('---')
        close = row.get('close_price', None)
        vol   = row.get('volume', None)
        rsi_v = row.get('rsi_14', None)
        c1, c2, c3 = st.columns(3)
        if close: c1.metric('Dernier prix', f"{close:,.0f} FCFA")
        if vol:   c2.metric('Volume', f"{int(vol):,}")
        if rsi_v: c3.metric('RSI 14', f"{rsi_v:.1f}",
                             delta='Survente' if rsi_v<30 else ('Surachat' if rsi_v>70 else 'Neutre'))

# ══════════════════════════════════════════════════════════════
# MODE : CONVERGENCE
# ══════════════════════════════════════════════════════════════
elif mode == 'Convergence':
    st.title('🎯 Convergence Multi-Horizons')
    st.caption('Actions classées dans le top N sur plusieurs horizons simultanément.')

    conv_n = st.slider('Taille du top à considérer', 5, 20, 10)

    # Construire tous les palmarès (dernière date uniquement pour convergence)
    all_tops: dict[str, set] = {}
    for tgt in LABELS:
        p = build_palmares(feat_df, tgt, top_n=conv_n, window_days=1)
        if not p.empty:
            all_tops[tgt] = set(p['symbol'].tolist())

    # Compter les apparitions
    from collections import Counter
    counter = Counter()
    for syms in all_tops.values():
        counter.update(syms)

    df_conv = pd.DataFrame(counter.items(), columns=['Symbole','Nb horizons'])
    df_conv = df_conv.sort_values('Nb horizons', ascending=False).reset_index(drop=True)

    # Détail par horizon
    for sym in df_conv['Symbole']:
        horizons_in = [LABELS[t] for t, syms in all_tops.items() if sym in syms]
        df_conv.loc[df_conv['Symbole']==sym, 'Horizons'] = ', '.join(horizons_in)

    df_conv['Signal'] = df_conv['Nb horizons'].apply(
        lambda n: '🔥 Très fort' if n >= 5 else ('⭐ Fort' if n >= 3 else ('👍 Modéré' if n >= 2 else '—')))

    st.markdown('### Actions présentes dans plusieurs tops')

    # Top convergents
    top_conv = df_conv[df_conv['Nb horizons'] >= 2]
    if top_conv.empty:
        st.info('Aucune action dans le top sur plusieurs horizons avec ces paramètres.')
    else:
        st.dataframe(
            top_conv.style
            .background_gradient(subset=['Nb horizons'], cmap='YlOrRd'),
            use_container_width=True, hide_index=True, height=400,
        )

        # Graphique convergence
        st.subheader('📊 Score de convergence')
        fig, ax = plt.subplots(figsize=(12, max(4, len(top_conv)*0.5)))
        fig.patch.set_facecolor('#1E2130')
        ax.set_facecolor('#1E2130')
        syms_c = top_conv['Symbole'].values
        vals_c = top_conv['Nb horizons'].values
        colors_c = ['#FF5722' if v>=5 else ('#FFC107' if v>=3 else '#4FC3F7') for v in vals_c]
        ax.barh(syms_c[::-1], vals_c[::-1], color=colors_c[::-1], edgecolor='none')
        ax.axvline(3, color='orange', ls='--', lw=1, alpha=0.7, label='Seuil fort (3)')
        ax.axvline(5, color='red',    ls='--', lw=1, alpha=0.7, label='Seuil très fort (5)')
        ax.set_xlabel('Nombre d\'horizons dans le top', color='white')
        ax.tick_params(colors='white')
        ax.spines[:].set_color('#2D3250')
        ax.legend(facecolor='#1E2130', labelcolor='white', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Matrice de présence
    with st.expander('📋 Matrice de présence détaillée'):
        rows = []
        all_syms = sorted(set(s for ss in all_tops.values() for s in ss))
        for sym in all_syms:
            row = {'Symbole': sym}
            for tgt, label in LABELS.items():
                row[label] = '✅' if sym in all_tops.get(tgt, set()) else '—'
            rows.append(row)
        df_mat = pd.DataFrame(rows)
        df_mat['Total'] = df_mat.iloc[:,1:].apply(lambda r: (r=='✅').sum(), axis=1)
        df_mat = df_mat.sort_values('Total', ascending=False)
        st.dataframe(df_mat, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════
# MODE : MÉTRIQUES
# ══════════════════════════════════════════════════════════════
elif mode == 'Métriques':
    st.title('📐 Performance des Modèles')

    ev = META.get('evaluation', {})
    if not ev:
        st.warning('Métriques non disponibles.')
    else:
        rows = []
        for tgt, vals in ev.items():
            sp  = vals.get('spearman', 0)
            acc = vals.get('accuracy', 0)
            rows.append({
                'Horizon':    LABELS.get(tgt, tgt),
                'Spearman ρ': round(sp, 4),
                'Accuracy':   round(acc*100, 2),
                'Signal':     '✅ Fort' if sp > 0.12 else ('⚠️ Moyen' if sp > 0.06 else '❌ Faible'),
            })
        df_ev = pd.DataFrame(rows)

        c1, c2 = st.columns([1.5,1])
        with c1:
            st.dataframe(
                df_ev.style
                .format({'Accuracy': '{:.2f}%'})
                .background_gradient(subset=['Spearman ρ'], cmap='RdYlGn')
                .background_gradient(subset=['Accuracy'], cmap='Blues'),
                use_container_width=True, hide_index=True,
            )
        with c2:
            st.markdown('#### Interprétation Spearman')
            st.markdown("""
| Valeur | Signal |
|--------|--------|
| > 0.12 | ✅ Fort |
| 0.06–0.12 | ⚠️ Moyen |
| < 0.06 | ❌ Faible |

**Note BRVM** : marché émergent peu liquide.
Un Spearman > 0.10 est considéré excellent
sur ce type de marché.
            """)

        # Graphique double axe
        fig3, ax3 = plt.subplots(figsize=(11, 4))
        fig3.patch.set_facecolor('#1E2130')
        ax3.set_facecolor('#1E2130')

        x      = np.arange(len(rows))
        labels = [r['Horizon'] for r in rows]
        sp_v   = [r['Spearman ρ'] for r in rows]
        acc_v  = [r['Accuracy'] for r in rows]

        bars1 = ax3.bar(x - 0.2, sp_v, 0.35, label='Spearman ρ',
                        color='#4FC3F7', edgecolor='none')
        ax3b  = ax3.twinx()
        bars2 = ax3b.bar(x + 0.2, acc_v, 0.35, label='Accuracy %',
                         color='#A5D6A7', edgecolor='none', alpha=0.8)

        ax3.axhline(0.10, color='orange', ls='--', lw=1.2, alpha=0.7, label='Seuil 0.10')
        ax3.set_xticks(x); ax3.set_xticklabels(labels, color='white')
        ax3.set_ylabel('Spearman ρ', color='#4FC3F7')
        ax3b.set_ylabel('Accuracy (%)', color='#A5D6A7')
        ax3.tick_params(colors='white'); ax3b.tick_params(colors='#A5D6A7')
        ax3.spines[:].set_color('#2D3250'); ax3b.spines[:].set_color('#2D3250')

        lines1, labs1 = ax3.get_legend_handles_labels()
        lines2, labs2 = ax3b.get_legend_handles_labels()
        ax3.legend(lines1+lines2, labs1+labs2,
                   facecolor='#1E2130', labelcolor='white', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        st.markdown('---')
        st.caption(
            f"Modèle {META.get('version')} | "
            f"Entraîné : {META.get('trained_at','')} | "
            f"Cutoff : {META.get('cutoff_date')} | "
            f"Train : {META.get('n_train',0):,} obs | "
            f"Test : {META.get('n_test',0):,} obs"
        )
