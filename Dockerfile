FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AMESDRAW_HOST=0.0.0.0 \
    LLM_PROVIDER=auto

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/
COPY frontend/ frontend/
COPY models/ models/
COPY scripts/ scripts/
COPY manage.py pyproject.toml .env.example ./

EXPOSE 5050

CMD ["sh", "-c", "gunicorn -w 2 --threads 4 --timeout 120 -b 0.0.0.0:${PORT:-5050} 'backend.main:create_app()'"]
