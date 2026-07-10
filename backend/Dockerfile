FROM python:3.11-slim

FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

COPY alembic.ini ./
COPY alembic ./alembic
COPY config.yaml ./config.yaml

CMD ["uvicorn", "app.v2.api:app", "--host", "0.0.0.0", "--port", "8000"]
