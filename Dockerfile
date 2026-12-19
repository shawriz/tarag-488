FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir huggingface_hub[hf_transfer]

COPY . .

RUN echo '#!/bin/sh\n\
echo "Downloading artifacts from Hugging Face Hub..."\n\
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download shawr/tarag-488-artifacts --repo-type dataset --local-dir /app/artifacts\n\
echo "Starting services..."\n\
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &\n\
sleep 3\n\
exec python frontend/app.py\n' > /start.sh && chmod +x /start.sh

EXPOSE 7860
CMD ["/start.sh"]