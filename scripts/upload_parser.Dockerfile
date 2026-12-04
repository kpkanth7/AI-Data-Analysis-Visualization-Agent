FROM python:3.11-slim-bookworm

RUN python -m pip install --no-cache-dir 'numpy>=1.26.0,<3.0' 'pandas>=2.2.0,<3.0' 'openpyxl>=3.1.0'
COPY scripts/inspect_upload.py /opt/daa/inspect_upload.py

ENV LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /job
USER 65532:65532
ENTRYPOINT ["python", "-I", "-B", "/opt/daa/inspect_upload.py", "--pipe"]
