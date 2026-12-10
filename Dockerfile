# Data drift analyzer (GitRepoAnalyzer): FastAPI API + scheduler. CPU only: the GPU stays
# reserved for the encoder. slim (glibc) and not alpine: numpy / scipy / scikit-learn have no musl wheels.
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

# No secret in the image: POSTGRES_PASSWORD, AUTH_SECRET, ADMIN_PASSWORD are passed at runtime (.env).
EXPOSE 8000

# A SINGLE worker: the "one analysis at a time" lock and the scheduler live in the process.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python healthcheck.py || exit 1
