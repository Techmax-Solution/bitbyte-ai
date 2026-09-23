FROM python:3.12-slim

WORKDIR /app

# System deps used by Pillow / some extraction paths
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY app ./app
COPY extract.py check_azure.py check_embeddings.py ./

RUN pip install --no-cache-dir -e .

EXPOSE 8000

# Create pgvector schema on boot, then serve on all interfaces.
CMD ["sh", "-c", "python -c \"from app.core.database import init_schema; init_schema()\" && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
