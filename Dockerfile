FROM python:3.12-slim

# Keeps Python output unbuffered and avoids writing .pyc files inside container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/logic \
    HF_HOME=/root/.cache/huggingface \
    TIKTOKEN_CACHE_DIR=/root/.cache/tiktoken

WORKDIR /app

# Install CPU PyTorch by default for a much smaller, faster image build.
# Override with: docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install torch --index-url "${TORCH_INDEX_URL}"

# Install project dependencies first to leverage Docker layer caching
COPY logic/requirements.txt /app/logic/requirements.txt
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install -r /app/logic/requirements.txt -r /app/backend/requirements.txt

# Copy application source code
COPY logic /app/logic
COPY backend /app/backend

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
