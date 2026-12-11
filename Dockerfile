# CPU-only serving image (demo inference on free-tier hardware). Training never
# happens in this image; it runs in Kaggle/Colab per docs/architecture.md.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

# Light core deps only; torch pulled from the CPU wheel index to keep the image small.
COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
 && pip install "fastapi>=0.111" "uvicorn[standard]>=0.30" "pydantic>=2.7" \
             "python-dotenv>=1.0" "httpx>=0.27" "numpy>=1.26" \
 && pip install -e .

EXPOSE 8000
HEALTHCHECK CMD python -c "import httpx; httpx.get('http://127.0.0.1:8000/health', timeout=5).raise_for_status()"

CMD ["uvicorn", "legal_qlora.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
