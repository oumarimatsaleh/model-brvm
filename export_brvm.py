"""
Export automatique PDF + Excel — BRVM Palmarès
===============================================
Usage :
  python export_brvm.py              # exporte les deux formats
  python export_brvm.py --excel      # Excel uniquement
  python export_brvm.py --pdf        # PDF uniquement
  python export_brvm.py --top 15     # top 15 au lieu de 10
"""

import argparse, io, json, sys, warnings, glob
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / 'models'
OUT_DIR    = BASE_DIR / 'exports'
OUT_DIR.mkdir(exist_ok=True)

LABELS = {
    'target_3j':'3 Jours','target_1sem':'1 Semaine','target_1m':'1 Mois',
    'target_3m':'3 Mois','target_6m':'6 Mois','target_12m':'12 Mois',
}
LONG_TERM = ['target_3m','target_6m','target_12m']

# ── Chargement ────────────────────────────────────────────────
def load_all():
    meta_path = MODELS_DIR / 'metadata_latest.json'
    if not meta_path.exists():
        raise FileNotFoundError('metadata_latest.json introuvable. Lancez run_brvm_v3.py.')
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    models_reg, models_clf, prophet_res, selected = {}, {}, {}, {}
    # Priorité bundles (1 fichier par horizon)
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
        # Fallback : anciens fichiers séparés
        selected = meta['selected_feats']
        for tgt in meta['horizons']:
            rp = MODELS_DIR / f'xgb_reg_{tgt}.joblib'
            cp = MODELS_DIR / f'xgb_clf_{tgt}.joblib'
            if rp.exists() and cp.exists():
                models_reg[tgt] = joblib.load(rp)
                models_clf[tgt] = joblib.load(cp)
        for tgt in LONG_TERM:
            pp = MODELS_DIR / f'prophet_{tgt}.joblib'
            if pp.exists():
                prophet_res[tgt] = joblib.load(pp)
    return meta, models_reg, models_clf, prophet_res, selected

def compute_rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def engineer_features_single(df):
    g = df.copy(); p, v = g['close_price'], g['volume']
    for w in [1,3,5,10,20]: g[f'lr_{w}d'] = np.log(p/p.shift(w))
    for w in [3,5,10,20,60]: g[f'mom_{w}d'] = p.pct_change(w)
    for w in [5,10,20,60]:   g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()
    g['vol_ratio_5_20']=g['vol_5d']/(g['vol_20d']+1e-9)
    g['vol_ratio_10_60']=g['vol_10d']/(g['vol_60d']+1e-9)
    g['atr_14']=g['lr_1d'].abs().rolling(14).mean()
    g['atr_28']=g['lr_1d'].abs().rolling(28).mean()
    g['rsi_7']=compute_rsi(p,7); g['rsi_14']=compute_rsi(p,14); g['rsi_21']=compute_rsi(p,21)
    g['rsi_zscore']=(g['rsi_14']-g['rsi_14'].rolling(60).mean())/(g['rsi_14'].rolling(60).std()+1e-9)
    ema10=p.ewm(span=10,adjust=False).mean()
    ema20=p.ewm(span=20,adjust=False).mean()
    ema50=p.ewm(span=50,adjust=False).mean()
    g['price_vs_ema10']=p/(ema10+1e-9)-1; g['price_vs_ema20']=p/(ema20+1e-9)-1
    g['price_vs_ema50']=p/(ema50+1e-9)-1; g['ema10_vs_ema50']=ema10/(ema50+1e-9)-1
    sma20=p.rolling(20).mean(); sma60=p.rolling(60).mean()
    g['price_vs_sma20']=p/(sma20+1e-9)-1; g['price_vs_sma60']=p/(sma60+1e-9)-1
    ema12=p.ewm(span=12,adjust=False).mean(); ema26=p.ewm(span=26,adjust=False).mean()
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

def load_last_obs():
    files = sorted(glob.glob(str(BASE_DIR / 'dataset_sgi_3d_*.csv')))
    if not files: raise FileNotFoundError('Aucun CSV dataset_sgi_3d trouvé.')
    df = pd.read_csv(files[-1])
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values(['symbol','date'], inplace=True)
    chunks = [engineer_features_single(g.copy()) for _, g in df.groupby('symbol')]
    feat_df = pd.concat(chunks)
    return (feat_df.replace([np.inf,-np.inf],np.nan)
                   .groupby('symbol').last().reset_index())

def build_all_palmares(last_obs, models_reg, models_clf, prophet_res, selected, top_n):
    all_palm = {}
    for tgt in models_reg:
        feats = selected[tgt]
        avail = [f for f in feats if f in last_obs.columns]
        df_l  = last_obs[['symbol']+avail].dropna().copy()
        if df_l.empty: continue
        X = df_l[avail].values
        df_l['pred_rend_%']   = models_reg[tgt].predict(X)
        df_l['prob_hausse_%'] = models_clf[tgt].predict_proba(X)[:,1]*100
        df_l['score']         = (df_l['pred_rend_%'].rank(pct=True)*0.60 +
                                  df_l['prob_hausse_%'].rank(pct=True)*0.40)
        if tgt in LONG_TERM and tgt in prophet_res:
            pf = pd.DataFrame([{'symbol':s,'prophet_%':v.get('pred_rend_prophet')}
                                for s,v in prophet_res[tgt].items()])
            df_l = df_l.merge(pf, on='symbol', how='left')
        all_palm[tgt] = (df_l.sort_values('score', ascending=False)
                            .head(top_n).reset_index(drop=True))
    return all_palm

# ── EXPORT EXCEL ──────────────────────────────────────────────
def export_excel(all_palm, meta, top_n, out_dir):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.chart import BarChart, Reference

    ts   = datetime.now().strftime('%Y%m%d_%H%M')
    path = out_dir / f'palmares_brvm_{ts}.xlsx'
    wb   = Workbook()
    wb.remove(wb.active)

    thin   = Side(style='thin', color='CCCCCC')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    RANK_C = ['FFD700','C0C0C0','CD7F32']

    # ── Résumé ──
    ws = wb.create_sheet('Resume')
    ws.merge_cells('A1:F1')
    ws['A1'] = 'BRVM — Palmarès Prédictif Multi-Horizons'
    ws['A1'].font      = Font(bold=True, size=16, color='1F4E79')
    ws['A1'].alignment = Alignment(horizontal='center')
    ws['A2'] = f'Généré le {datetime.now().strftime("%d/%m/%Y à %H:%M")} | Modèle {meta.get("version")} | Cutoff : {meta.get("cutoff_date")}'
    ws['A2'].font = Font(italic=True, color='808080')
    ws.append([])

    headers = ['Horizon','Rang 1','Rang 2','Rang 3','Signal Top1','Prob Hausse Top1']
    ws.append(headers)
    for cell in ws[4]:
        cell.font      = Font(bold=True, color='FFFFFF')
        cell.fill      = PatternFill('solid', fgColor='1F4E79')
        cell.alignment = Alignment(horizontal='center')
        cell.border    = border

    for tgt, palm in all_palm.items():
        row = [LABELS.get(tgt, tgt)]
        for i in range(min(3, len(palm))):
            row.append(palm.iloc[i]['symbol'])
        for _ in range(3-min(3, len(palm))): row.append('-')
        top1 = palm.iloc[0]
        row.append('HAUSSE' if top1['pred_rend_%']>0 else 'BAISSE')
        row.append(f"{top1['prob_hausse_%']:.1f}%")
        ws.append(row)
        last_row = ws.max_row
        ws.cell(last_row, 5).font = Font(
            color='276221' if top1['pred_rend_%']>0 else '9C0006', bold=True)

    for col, w in zip('ABCDEF', [14,12,12,12,12,16]):
        ws.column_dimensions[col].width = w

    # ── Feuille par horizon ──
    for tgt, palm in all_palm.items():
        ws2    = wb.create_sheet(LABELS.get(tgt, tgt))
        header = ['Rang','Symbole','Rend. Prédit %','Prob. Hausse %','Score']
        if 'prophet_%' in palm.columns:
            header.append('Prophet % (INFO)')
        ws2.append(header)
        for cell in ws2[1]:
            cell.font      = Font(bold=True, color='FFFFFF')
            cell.fill      = PatternFill('solid', fgColor='1F4E79')
            cell.alignment = Alignment(horizontal='center')
            cell.border    = border

        for i, row in palm.iterrows():
            data = [i+1, row['symbol'],
                    round(float(row['pred_rend_%']),2),
                    round(float(row['prob_hausse_%']),1),
                    round(float(row['score']),4)]
            if 'prophet_%' in palm.columns:
                v = row.get('prophet_%')
                data.append(round(float(v),2) if pd.notna(v) else 'N/A')
            ws2.append(data)
            erow = ws2[ws2.max_row]
            bg = RANK_C[i] if i<3 else ('F2F2F2' if i%2==0 else 'FFFFFF')
            for cell in erow:
                cell.fill      = PatternFill('solid', fgColor=bg)
                cell.alignment = Alignment(horizontal='center')
                cell.border    = border
            rend = float(row['pred_rend_%'])
            erow[2].fill = PatternFill('solid', fgColor='C6EFCE' if rend>0 else 'FFC7CE')
            erow[2].font = Font(color='276221' if rend>0 else '9C0006', bold=True)

        for col_idx in range(1, len(header)+1):
            ws2.column_dimensions[get_column_letter(col_idx)].width = 18

        # Mini graphique barres
        chart = BarChart()
        chart.type   = 'bar'
        chart.title  = f'Rendements Prédits — {LABELS.get(tgt,tgt)}'
        chart.y_axis.title = 'Rendement %'
        chart.width  = 20; chart.height = 12
        data_ref  = Reference(ws2, min_col=3, min_row=1, max_row=len(palm)+1)
        cats_ref  = Reference(ws2, min_col=2, min_row=2, max_row=len(palm)+1)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        ws2.add_chart(chart, f'H2')

    # ── Métriques ──
    ws3 = wb.create_sheet('Metriques')
    ws3.append(['Horizon','Spearman ρ','Accuracy','Cutoff','N Train','N Test','Signal'])
    for cell in ws3[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='1F4E79')
        cell.alignment = Alignment(horizontal='center')
    for tgt, ev in meta.get('evaluation',{}).items():
        sp  = ev.get('spearman',0)
        acc = ev.get('accuracy',0)
        ws3.append([LABELS.get(tgt,tgt), round(sp,4), f'{acc*100:.2f}%',
                    meta.get('cutoff_date'), meta.get('n_train'), meta.get('n_test'),
                    'Fort' if sp>0.12 else ('Moyen' if sp>0.06 else 'Faible')])
    for col, w in zip('ABCDEFG',[14,12,12,14,10,10,10]):
        ws3.column_dimensions[col].width = w

    wb.save(path)
    print(f'  Excel : {path}')
    return path

# ── EXPORT PDF ────────────────────────────────────────────────
def export_pdf(all_palm, meta, top_n, out_dir):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                    Paragraph, Spacer, HRFlowable, Image)

    ts   = datetime.now().strftime('%Y%m%d_%H%M')
    path = out_dir / f'palmares_brvm_{ts}.pdf'

    doc  = SimpleDocTemplate(str(path), pagesize=landscape(A4),
                             leftMargin=1.5*cm, rightMargin=1.5*cm,
                             topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles  = getSampleStyleSheet()
    story   = []

    BLUE_C   = colors.HexColor('#1F4E79')
    GOLD_C   = colors.HexColor('#FFD700')
    SILVER_C = colors.HexColor('#C0C0C0')
    BRONZE_C = colors.HexColor('#CD7F32')
    GREEN_C  = colors.HexColor('#C6EFCE')
    GREEN_T  = colors.HexColor('#276221')
    RED_C    = colors.HexColor('#FFC7CE')
    RED_T    = colors.HexColor('#9C0006')
    LGRAY_C  = colors.HexColor('#F2F2F2')

    title_style = ParagraphStyle('T', parent=styles['Title'],
                                 fontSize=20, textColor=BLUE_C, spaceAfter=4)
    sub_style   = ParagraphStyle('S', parent=styles['Normal'],
                                 fontSize=9, textColor=colors.grey)
    h2_style    = ParagraphStyle('H2', parent=styles['Heading2'],
                                 fontSize=13, textColor=BLUE_C,
                                 spaceBefore=12, spaceAfter=6)

    story.append(Paragraph('BRVM — Palmarès Prédictif Multi-Horizons', title_style))
    story.append(Paragraph(
        f'Généré le {datetime.now().strftime("%d/%m/%Y à %H:%M")}  |  '
        f'Modèle {meta.get("version")}  |  Cutoff : {meta.get("cutoff_date")}  |  '
        f'Actions analysées : {meta.get("n_symbols")}', sub_style))
    story.append(HRFlowable(width='100%', color=BLUE_C, thickness=2, spaceAfter=14))

    col_w = [1.5*cm, 3.5*cm, 4*cm, 4*cm, 3*cm]

    for tgt, palm in all_palm.items():
        story.append(Paragraph(f'Horizon — {LABELS.get(tgt,tgt)}', h2_style))
        has_prophet = 'prophet_%' in palm.columns
        headers     = ['Rang','Symbole','Rend. Prédit %','Prob. Hausse %','Score']
        widths      = col_w[:]
        if has_prophet:
            headers.append('Prophet % (INFO)')
            widths.append(3.5*cm)

        data = [headers]
        for i, row in palm.iterrows():
            rend = float(row['pred_rend_%'])
            r = [str(i+1), str(row['symbol']),
                 f'{rend:+.2f}%', f'{float(row["prob_hausse_%"]):.1f}%',
                 f'{float(row["score"]):.3f}']
            if has_prophet:
                v = row.get('prophet_%')
                r.append(f'{float(v):+.2f}%' if pd.notna(v) else 'N/A')
            data.append(r)

        cmds = [
            ('BACKGROUND', (0,0),(-1,0), BLUE_C),
            ('TEXTCOLOR',  (0,0),(-1,0), colors.white),
            ('FONTNAME',   (0,0),(-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0),(-1,-1), 8.5),
            ('ALIGN',      (0,0),(-1,-1), 'CENTER'),
            ('VALIGN',     (0,0),(-1,-1), 'MIDDLE'),
            ('ROWHEIGHT',  (0,0),(-1,-1), 16),
            ('GRID',       (0,0),(-1,-1), 0.4, colors.lightgrey),
        ]
        for i in range(1, len(data)):
            bg = {1:GOLD_C,2:SILVER_C,3:BRONZE_C}.get(i, LGRAY_C if i%2==0 else colors.white)
            cmds.append(('BACKGROUND', (0,i),(-1,i), bg))
            try:
                rend = float(data[i][2].replace('%','').replace('+',''))
                if rend > 0:
                    cmds += [('BACKGROUND',(2,i),(2,i),GREEN_C),
                              ('TEXTCOLOR', (2,i),(2,i),GREEN_T)]
                elif rend < 0:
                    cmds += [('BACKGROUND',(2,i),(2,i),RED_C),
                              ('TEXTCOLOR', (2,i),(2,i),RED_T)]
            except Exception: pass

        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle(cmds))
        story.append(t)
        story.append(Spacer(1, 0.4*cm))

    # Page métriques
    story.append(HRFlowable(width='100%', color=BLUE_C, thickness=1, spaceBefore=16))
    story.append(Paragraph('Performance des Modèles XGBoost', h2_style))
    ev = meta.get('evaluation',{})
    if ev:
        m_data = [['Horizon','Spearman ρ','Accuracy','Signal']]
        for tgt, vals in ev.items():
            sp  = vals.get('spearman',0)
            acc = vals.get('accuracy',0)
            sig = 'Fort ✓' if sp>0.12 else ('Moyen ~' if sp>0.06 else 'Faible ×')
            m_data.append([LABELS.get(tgt,tgt),f'{sp:.4f}',f'{acc*100:.2f}%',sig])
        mt = Table(m_data, colWidths=[4*cm,4*cm,4*cm,4*cm])
        mt.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),BLUE_C),
            ('TEXTCOLOR', (0,0),(-1,0),colors.white),
            ('FONTNAME',  (0,0),(-1,0),'Helvetica-Bold'),
            ('FONTSIZE',  (0,0),(-1,-1),9),
            ('ALIGN',     (0,0),(-1,-1),'CENTER'),
            ('GRID',      (0,0),(-1,-1),0.4,colors.lightgrey),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LGRAY_C]),
        ]))
        story.append(mt)

    story.append(Spacer(1,0.5*cm))
    story.append(Paragraph(
        f'Train : {meta.get("n_train"):,} obs  |  Test : {meta.get("n_test"):,} obs  |  '
        f'Actions : {meta.get("n_symbols")}  |  Généré automatiquement — BRVM ML Pipeline v3',
        ParagraphStyle('footer', parent=styles['Normal'], fontSize=7,
                       textColor=colors.grey, alignment=1)))

    doc.build(story)
    print(f'  PDF  : {path}')
    return path

# ── MAIN ──────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export BRVM Palmarès')
    parser.add_argument('--excel',  action='store_true', help='Export Excel uniquement')
    parser.add_argument('--pdf',    action='store_true', help='Export PDF uniquement')
    parser.add_argument('--top',    type=int, default=10, help='Top N actions (défaut: 10)')
    args = parser.parse_args()

    do_excel = args.excel or (not args.excel and not args.pdf)
    do_pdf   = args.pdf   or (not args.excel and not args.pdf)

    print('='*60)
    print('BRVM — Export automatique Palmarès')
    print('='*60)
    print(f'  Top N   : {args.top}')
    print(f'  Excel   : {"oui" if do_excel else "non"}')
    print(f'  PDF     : {"oui" if do_pdf else "non"}')
    print()

    print('Chargement des modèles...')
    meta, models_reg, models_clf, prophet_res, selected = load_all()
    print(f'  {len(models_reg)} modèles chargés')

    print('Chargement et feature engineering...')
    last_obs = load_last_obs()
    print(f'  {last_obs["symbol"].nunique()} actions')

    print('Calcul des palmarès...')
    all_palm = build_all_palmares(last_obs, models_reg, models_clf,
                                  prophet_res, selected, args.top)
    print(f'  {len(all_palm)} horizons calculés')

    print('\nExport...')
    if do_excel:
        export_excel(all_palm, meta, args.top, OUT_DIR)
    if do_pdf:
        export_pdf(all_palm, meta, args.top, OUT_DIR)

    print(f'\nDone. Fichiers dans : {OUT_DIR}')
