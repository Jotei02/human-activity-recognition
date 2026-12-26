# One image for the gateway and the workers. Build from the repo root: docker build -f pipeline/Dockerfile .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app

COPY requirements-serve.txt requirements-pipeline.txt ./
RUN pip install -r requirements-pipeline.txt

COPY utils/ utils/
COPY pipeline/ pipeline/
COPY web/ web/
COPY model/hhar/ model/hhar/
COPY model/server/ model/server/

RUN useradd --no-create-home har
USER har
CMD ["python", "-m", "pipeline.worker"]
