# Path-ND foundation pipeline, CPU part (intake + QC + bank runner).
# NOT BUILT YET: there is no docker/podman on the machine this was written on.
#   docker build -t pathnd-foundation foundation/
#   docker run --rm -v /path/to/bank:/bank pathnd-foundation python run_bank.py /bank
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY intake.py scan.py run_bank.py stains.json ./
COPY tests ./tests
LABEL org.opencontainers.image.title="pathnd-foundation" org.opencontainers.image.version="scan-0.5"
CMD ["python", "run_bank.py", "--help"]
