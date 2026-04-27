"""
brvm_features.py — Features spécifiques à la BRVM
===================================================
Module partagé par tous les scripts d'entraînement.
Capture les règles de marché propres à la BRVM :

  1. Limit Up / Limit Down ±7.5%
     - at_limit_streak    : jours consécutifs en limite
     - post_limit_signal  : signal de continuation après un limit up
     - limit_up_5d / 10d  : fréquence limite sur fenêtre glissante

  2. Suspension de cotation
     - suspension_flag    : volume = 0 (action potentiellement suspendue)
     - suspension_streak  : jours consécutifs sans volume

  3. Règlement T+3
     - t3_friday          : vendredi → acheteur règle mercredi = signal d'achat
     - t3_thursday        : jeudi → règlement lundi = signal faible
     - t3_week_buy_signal : pression acheteuse de fin de semaine

  4. Séances lundi→vendredi
     - already captured via jour_semaine, est_lundi, est_vendredi
     - Ajout : debut_semaine_brvm, fin_semaine_brvm pour renforcer le signal
"""

import numpy as np
import pandas as pd

BRVM_LIMIT = 7.4   # ±7.5% avec tolérance arrondi

# ─── Liste complète des nouvelles features ───────────────────────
BRVM_FEATURE_COLS = [
    # Limit Up / Down
    'limit_up_streak',
    'limit_down_streak',
    'at_limit_streak',
    'limit_up_5d',
    'limit_up_10d',
    'limit_down_5d',
    'post_limit_up_1d',
    'post_limit_up_2d',
    'post_limit_down_1d',
    # Suspension
    'suspension_flag',
    'suspension_streak',
    'post_suspension',
    # T+3 Settlement
    't3_friday',
    't3_thursday',
    't3_week_buy_pressure',
    # Inertie renforcée
    'limit_momentum',        # limit_up_streak × ret_1d
    'limit_vol_signal',      # limit_up pendant pic de volume
]


def _streak_counter(binary_series):
    """Compte les jours consécutifs où la série vaut 1."""
    cnt, out = 0, []
    for v in binary_series:
        cnt = cnt + 1 if v else 0
        out.append(cnt)
    return pd.Series(out, index=binary_series.index)


def add_brvm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute les features BRVM-spécifiques à un DataFrame déjà groupé par symbole.

    Input  : df avec colonnes [symbol, date, close_price, volume, ...]
    Output : df enrichi avec les colonnes BRVM_FEATURE_COLS
    """
    chunks = []

    for sym, g in df.groupby('symbol', sort=False):
        g = g.sort_values('date').copy()
        p = g['close_price']
        v = g['volume']

        # ── Variation journalière en % ────────────────────────────
        ret_1d_pct = p.pct_change() * 100

        # ════════════════════════════════════════════════════════
        # 1. LIMIT UP / LIMIT DOWN ±7.5%
        # ════════════════════════════════════════════════════════

        at_up   = (ret_1d_pct >=  BRVM_LIMIT).astype(int)
        at_down = (ret_1d_pct <= -BRVM_LIMIT).astype(int)

        # Streak consécutif
        g['limit_up_streak']   = _streak_counter(at_up)
        g['limit_down_streak'] = _streak_counter(at_down)

        # Signal combiné : positif = bloqué UP, négatif = bloqué DOWN
        g['at_limit_streak'] = g['limit_up_streak'] - g['limit_down_streak']

        # Fréquence sur fenêtre glissante
        g['limit_up_5d']   = at_up.rolling(5).sum()    # nb limit up sur 5j
        g['limit_up_10d']  = at_up.rolling(10).sum()   # nb limit up sur 10j
        g['limit_down_5d'] = at_down.rolling(5).sum()  # nb limit down sur 5j

        # Signal de continuation : jour J+1 et J+2 après un limit up
        # → une action bloquée à +7.5% a souvent des acheteurs frustrés
        #   qui rachètent le lendemain à l'ouverture
        g['post_limit_up_1d']   = at_up.shift(1).fillna(0)   # hier était limit up
        g['post_limit_up_2d']   = at_up.shift(2).fillna(0)   # avant-hier était limit up
        g['post_limit_down_1d'] = at_down.shift(1).fillna(0) # hier était limit down

        # ════════════════════════════════════════════════════════
        # 2. SUSPENSION DE COTATION (volume = 0)
        # ════════════════════════════════════════════════════════

        # Une action avec volume = 0 est probablement suspendue
        suspended = (v == 0).astype(int)
        g['suspension_flag']   = suspended
        g['suspension_streak'] = _streak_counter(suspended)

        # Jour de reprise après suspension = fort signal (demande accumulée)
        g['post_suspension'] = suspended.shift(1).fillna(0).astype(int) * (1 - suspended)

        # ════════════════════════════════════════════════════════
        # 3. RÈGLEMENT T+3 — Effets de fin de semaine
        # ════════════════════════════════════════════════════════

        dow = g['date'].dt.dayofweek   # 0=lundi ... 4=vendredi

        # Vendredi = acheteur vendredi règle mercredi (T+3)
        # → acheteur est motivé car il a tout le week-end + lundi + mardi
        # → crée une pression d'achat le vendredi après-midi
        g['t3_friday'] = (dow == 4).astype(int)

        # Jeudi = règlement lundi → acheteur hésite (week-end)
        # → signal d'achat plus faible
        g['t3_thursday'] = (dow == 3).astype(int)

        # Pression acheteuse de fin de semaine (jeudi + vendredi)
        # Combinée avec streak : si on monte jeudi ET vendredi = signal fort
        streak_up = (g.get('streak', pd.Series(0, index=g.index)) > 0).astype(int) \
                    if 'streak' in g.columns else pd.Series(0, index=g.index)
        g['t3_week_buy_pressure'] = ((dow >= 3).astype(int) * (1 + streak_up))

        # ════════════════════════════════════════════════════════
        # 4. FEATURES COMPOSÉES (Limit × Momentum, Limit × Volume)
        # ════════════════════════════════════════════════════════

        # Limit up + momentum positif = signal très fort
        g['limit_momentum'] = g['limit_up_streak'] * ret_1d_pct.clip(0, 10)

        # Limit up pendant un pic de volume = demande institutionnelle
        v20 = v.rolling(20).mean()
        vol_spike = v / (v20 + 1e-9)
        g['limit_vol_signal'] = g['limit_up_streak'] * vol_spike.clip(0, 5)

        chunks.append(g)

    return pd.concat(chunks).sort_values(['symbol', 'date']).reset_index(drop=True)


def get_available_brvm_features(df: pd.DataFrame) -> list:
    """Retourne les colonnes BRVM_FEATURE_COLS présentes dans df."""
    return [f for f in BRVM_FEATURE_COLS if f in df.columns]
