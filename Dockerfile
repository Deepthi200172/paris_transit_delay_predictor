# ---------- Base image ----------
FROM pytorch/pytorch:2.4.0-cpu

# ---------- Working directory ----------
WORKDIR /app

# ---------- Copy project ----------
COPY . /app

# ---------- System packages ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential python3-dev && rm -rf /var/lib/apt/lists/*

# ---------- Python dependencies ----------
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# ---------- Use Render's assigned PORT ----------
ENV PORT=8000
EXPOSE 8000

# ---------- Run FastAPI (Render-compatible) ----------
CMD ["bash", "-c", "uvicorn src.serve_app:app --host 0.0.0.0 --port $PORT"]


