FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    MPLBACKEND=Agg

WORKDIR /app

# CPU-only PyTorch (GPU training happens on Google Colab)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# Source code is bind-mounted at runtime (see docker-compose.yml)
CMD ["python", "-c", "print('Use: docker compose run --rm app python -m src.<module>')"]
