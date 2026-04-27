"""
refresh_data.py
===============
Pipeline d'actualisation hebdomadaire des données et du modèle BRVM.

Lance dans l'ordre :
  1. dataset-gen (1).py 30  → données SGI fraîches (target + prix SGI)
  2. prepare_data_1m.py      → fusion GitHub OHLCV + SGI
  3. update_fundamentals.py  → snapshot indicator.csv (beta, RSI, etc.)
  4. build_historical_fundamentals.py → features annuelles historiques
  5. run_brvm_1m.py           → ré-entraînement du modèle (optionnel)
  6. track_palmares.py --save → sauvegarde du palmarès du jour

Usage :
  python refresh_data.py              # tout sauf ré-entraînement
  python refresh_data.py --retrain    # avec ré-entraînement modèle
  python refresh_data.py --sgi-only   # juste les données SGI (rapide)
  python refresh_data.py --no-sgi     # tout sauf SGI (si pas de connexion SGI)

Logs sauvegardés dans : logs/refresh_YYYYMMDD_HHMM.log
"""

import sys
import subprocess
import argparse
import time
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
LOGS_DIR  = BASE_DIR / 'logs'
LOGS_DIR.mkdir(exist_ok=True)

PYTHON    = sys.executable   # même Python que celui qui lance ce script
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M')
LOG_PATH  = LOGS_DIR / f'refresh_{TIMESTAMP}.log'

# ─────────────────────────────────────────────────────────────
# ARGUMENTS
# ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Pipeline actualisation données BRVM')
parser.add_argument('--retrain',  action='store_true', help='Ré-entraîner le modèle après actualisation')
parser.add_argument('--sgi-only', action='store_true', help='Seulement les données SGI')
parser.add_argument('--no-sgi',   action='store_true', help='Ignorer l\'étape SGI')
parser.add_argument('--no-track', action='store_true', help='Ne pas sauvegarder le palmarès')
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
class Logger:
    """Écrit dans stdout ET dans le fichier de log."""
    def __init__(self, path):
        self.path = path
        self.fh   = open(path, 'w', encoding='utf-8')

    def log(self, msg=''):
        print(msg)
        self.fh.write(msg + '\n')
        self.fh.flush()

    def close(self):
        self.fh.close()

logger = Logger(LOG_PATH)
log = logger.log

def run_step(step_name, cmd, timeout=1800):
    """
    Exécute une commande et renvoie (success, duration, stdout, stderr).
    timeout : secondes (défaut 30 min)
    """
    log(f"\n{'─'*60}")
    log(f"  ÉTAPE : {step_name}")
    log(f"  Commande : {' '.join(str(c) for c in cmd)}")
    log(f"  Début : {datetime.now().strftime('%H:%M:%S')}")
    log(f"{'─'*60}")

    t0 = time.time()
    try:
        # PYTHONIOENCODING=utf-8 : corrige les erreurs d'emoji sur Windows cp1252
        env = {**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
        result = subprocess.run(
            cmd,
            capture_output=False,   # affiche directement dans le terminal
            text=True,
            timeout=timeout,
            cwd=str(BASE_DIR),
            encoding='utf-8',
            errors='replace',
            env=env,
        )
        duration = time.time() - t0
        success  = result.returncode == 0
        status   = "✓ OK" if success else f"✗ ERREUR (code {result.returncode})"
        log(f"\n  {status} — durée : {duration:.0f}s")
        return success, duration

    except subprocess.TimeoutExpired:
        duration = time.time() - t0
        log(f"\n  ✗ TIMEOUT après {timeout}s")
        return False, duration

    except Exception as e:
        duration = time.time() - t0
        log(f"\n  ✗ EXCEPTION : {e}")
        return False, duration

# ─────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────
log("=" * 60)
log(f"  REFRESH PIPELINE — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
log(f"  Log : {LOG_PATH}")
log("=" * 60)

results = {}   # step_name → (success, duration)

# ── Étape 1 : Données SGI (target + prix) ───────────────────
if not args.no_sgi:
    # dataset-gen (1).py a un espace dans le nom → on passe via -c
    sgi_script = BASE_DIR / 'dataset-gen (1).py'
    if sgi_script.exists():
        ok, dur = run_step(
            "Données SGI (30 jours)",
            [PYTHON, str(sgi_script), '30'],
            timeout=300
        )
        results['sgi'] = (ok, dur)
        if not ok:
            log("  AVERTISSEMENT : données SGI non actualisées.")
            log("  Le pipeline continue avec les anciennes données SGI.")
    else:
        log(f"\n  AVERTISSEMENT : {sgi_script.name} introuvable — étape SGI ignorée.")
        results['sgi'] = (False, 0)

if args.sgi_only:
    log("\n  Mode --sgi-only : arrêt après SGI.")
    logger.close()
    sys.exit(0 if results.get('sgi', (False,))[0] else 1)

# ── Étape 2 : Fusion GitHub OHLCV + SGI ─────────────────────
ok, dur = run_step(
    "Fusion GitHub OHLCV + SGI (prepare_data_1m)",
    [PYTHON, str(BASE_DIR / 'prepare_data_1m.py')],
    timeout=1200   # peut prendre jusqu'à 20 min (48 tickers × delay)
)
results['prepare'] = (ok, dur)

if not ok:
    log("  ERREUR CRITIQUE : impossible de construire le dataset enrichi.")
    log("  Vérifiez la connexion internet et les fichiers SGI.")

# ── Étape 3 : Snapshot indicateurs (beta, RSI, etc.) ────────
ok, dur = run_step(
    "Snapshot indicators (update_fundamentals)",
    [PYTHON, str(BASE_DIR / 'update_fundamentals.py')],
    timeout=300
)
results['fundamentals'] = (ok, dur)

# ── Étape 4 : Features historiques annuelles ────────────────
ok, dur = run_step(
    "Features annuelles historiques (build_historical_fundamentals)",
    [PYTHON, str(BASE_DIR / 'build_historical_fundamentals.py')],
    timeout=600
)
results['hist_fund'] = (ok, dur)

# ── Étape 5 : Ré-entraînement modèle (optionnel) ────────────
if args.retrain:
    ok, dur = run_step(
        "Ré-entraînement modèle 1 mois (run_brvm_1m)",
        [PYTHON, str(BASE_DIR / 'run_brvm_1m.py')],
        timeout=3600   # 1h max
    )
    results['retrain'] = (ok, dur)
else:
    log(f"\n{'─'*60}")
    log("  ÉTAPE 5 (ré-entraînement) : ignorée.")
    log("  Ajoutez --retrain pour ré-entraîner le modèle.")
    log(f"{'─'*60}")

# ── Étape 6 : Sauvegarder le palmarès du jour ───────────────
if not args.no_track:
    track_script = BASE_DIR / 'track_palmares.py'
    if track_script.exists():
        ok, dur = run_step(
            "Sauvegarde palmarès du jour (track_palmares --save)",
            [PYTHON, str(track_script), '--save'],
            timeout=120
        )
        results['track'] = (ok, dur)
    else:
        log(f"\n  track_palmares.py introuvable — palmarès non sauvegardé.")

# ─────────────────────────────────────────────────────────────
# RÉSUMÉ FINAL
# ─────────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("  RÉSUMÉ DU PIPELINE")
log("=" * 60)

total_dur  = sum(d for _, d in results.values())
n_ok       = sum(1 for ok, _ in results.values() if ok)
n_total    = len(results)

step_labels = {
    'sgi':          'Données SGI',
    'prepare':      'Fusion GitHub + SGI',
    'fundamentals': 'Snapshot indicateurs',
    'hist_fund':    'Features historiques',
    'retrain':      'Ré-entraînement modèle',
    'track':        'Sauvegarde palmarès',
}

for step, (ok, dur) in results.items():
    status = "✓" if ok else "✗"
    label  = step_labels.get(step, step)
    log(f"  {status}  {label:<35} {dur:>6.0f}s")

log(f"\n  Total : {n_ok}/{n_total} étapes réussies | durée totale : {total_dur:.0f}s")
log(f"  Log complet : {LOG_PATH}")
log(f"  Fin : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

logger.close()

sys.exit(0 if n_ok == n_total else 1)
