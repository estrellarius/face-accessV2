FROM python:3.10

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/face-access

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p logs data known_faces

RUN python - <<'EOF'
from deepface import DeepFace
DeepFace.build_model("SFace")
EOF

CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]