FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir -r requirements-serving.txt
COPY data_contract.yaml .
COPY src/api.py src/api.py
COPY src/monitoring.py src/monitoring.py
USER 65532:65532
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
