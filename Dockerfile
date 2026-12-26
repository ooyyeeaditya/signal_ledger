FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SIGNALLEDGER_DB=/app/data/signal.sqlite3
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m appuser
COPY backend backend
COPY frontend frontend
COPY data/import_example.csv data/import_example.csv
COPY data/neural_metrics.json data/neural_metrics.json
COPY docs/rag_benchmark_lexical.json docs/rag_benchmark_hybrid.json docs/
RUN mkdir -p /app/data/store && chown -R appuser:appuser /app/data
USER appuser
EXPOSE 8000
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000"]
