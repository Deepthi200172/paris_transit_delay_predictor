FROM pytorch/pytorch:latest

WORKDIR /app
COPY . /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gfortran libblas-dev liblapack-dev python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000
CMD ["uvicorn", "src.serve_app:app", "--host", "0.0.0.0", "--port", "8000"]


