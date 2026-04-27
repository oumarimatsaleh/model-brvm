# ── Image de base ─────────────────────────────────────────────
FROM python:3.11-slim

# ── Métadonnées ───────────────────────────────────────────────
LABEL maintainer="BRVM ML Team"
LABEL description="API FastAPI — Prédiction palmarès BRVM (XGBoost)"
LABEL version="v3.0"

# ── Variables d'environnement ─────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_PORT=8000 \
    API_HOST=0.0.0.0 \
    API_WORKERS=1 \
    LOG_LEVEL=info

# ── Répertoire de travail ─────────────────────────────────────
WORKDIR /app

# ── Dépendances système (nécessaires pour certains packages) ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Dépendances Python ────────────────────────────────────────
# Copier en premier pour profiter du cache Docker
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Code de l'application ─────────────────────────────────────
COPY api_brvm.py .
COPY brvm_features.py .

# ── Modèles ML (bundles pré-entraînés) ───────────────────────
COPY models/ ./models/

# ── Données BRVM (embarquées dans l'image) ───────────────────
# Mises à jour via docker push → Watchtower redémarre automatiquement
COPY data/ ./data/

# ── Utilisateur non-root (sécurité) ──────────────────────────
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ── Port exposé ───────────────────────────────────────────────
EXPOSE ${API_PORT}

# ── Healthcheck ───────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${API_PORT}/')" \
    || exit 1

# ── Démarrage ─────────────────────────────────────────────────
# Utilise les variables d'env pour le port (configurable via .env)
CMD ["sh", "-c", "uvicorn api_brvm:app \
    --host ${API_HOST} \
    --port ${API_PORT} \
    --workers ${API_WORKERS} \
    --log-level ${LOG_LEVEL}"]
