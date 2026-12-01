FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Upgrade pip & install CPU-only PyTorch first, then PyG and web/ML packages (shared cache layer with client)
RUN pip install --no-cache-dir --upgrade pip typing-extensions && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        torch-geometric \
        "numpy>=2.0.0,<2.3.0" \
        "scikit-learn>=1.6.1,<1.7.0" \
        joblib \
        pandas \
        fastapi \
        "uvicorn[standard]" \
        python-multipart \
        jinja2 \
        httpx \
        websockets

COPY shared/ /app/shared/
COPY data/ /app/data/
COPY server/ /app/server/

EXPOSE 8000

CMD ["uvicorn", "server.server_app:app", "--host", "0.0.0.0", "--port", "8000"]
