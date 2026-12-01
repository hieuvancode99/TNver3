FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Shared PyTorch CPU + PyG layer first (reuses exact Docker cache with server/Dockerfile!)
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

# Edge network defense & packet capture utilities (iptables + libpcap + scapy)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        iptables \
        libpcap0.8 \
        iproute2 \
        procps && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir scapy

COPY shared/ /app/shared/
COPY data/ /app/data/
COPY client/ /app/client/

EXPOSE 8080 9999/tcp 9999/udp

CMD ["uvicorn", "client.client_app:app", "--host", "0.0.0.0", "--port", "8080"]
