FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/agrovision
WORKDIR /opt/agrovision

FROM base AS api
COPY requirements.txt requirements-api.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt -r requirements-api.txt
COPY src src
COPY configs configs
COPY api api
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui
COPY requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src/geo/field.py src/geo/field.py
COPY app app
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM base AS tracking
COPY requirements-tracking.txt ./
RUN pip install --no-cache-dir -r requirements-tracking.txt
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////tracking/mlflow.db", "--serve-artifacts", "--artifacts-destination", "/tracking/artifacts"]
