FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/vendor CLARICASE_ENV=demo CLARICASE_DATA_DIR=/data \
    CLARICASE_STATIC_DIR=/app/web/dist WEB_CONCURRENCY=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY deploy/azure/requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir -r requirements.lock \
    && useradd --uid 10001 --create-home app \
    && mkdir -p /data && chown app:app /data
COPY src /app/src
COPY platform/shared/src/claricase_platform_shared /app/vendor/claricase_platform_shared
COPY platform/services/issue-api/src/issue_api /app/vendor/issue_api
COPY data/preparation /app/data/preparation
COPY data/processed/team_mapping.csv data/processed/issue_mapping.csv /app/data/processed/
COPY docs/metrics/improved_model_1/model.joblib /app/docs/metrics/improved_model_1/model.joblib
COPY web/dist /app/web/dist
USER app
EXPOSE 8000
CMD ["uvicorn", "src.app.demo_api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*", "--timeout-graceful-shutdown", "120"]
