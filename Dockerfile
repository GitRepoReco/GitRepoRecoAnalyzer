# Analyseur de dérive des données (GitRepoAnalyzer) : API FastAPI + planificateur. CPU uniquement : le GPU reste
# réservé à l'encodeur. slim (glibc) et non alpine : numpy / scipy / scikit-learn n'ont pas de wheels musl.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    NUMBA_NUM_THREADS=2 \
    NUMBA_CACHE_DIR=/tmp/numba

ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ .

# Aucun secret dans l'image : POSTGRES_PASSWORD, AUTH_SECRET, ADMIN_PASSWORD sont passés à l'exécution (.env).
EXPOSE 8000

# UN SEUL worker : le verrou "une analyse à la fois" et le planificateur vivent dans le processus.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python healthcheck.py || exit 1
