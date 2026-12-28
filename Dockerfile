# The web site and API in one container. Needs the trained model on disk
# (artifacts/ner/best), because model files are not stored in git.
#   docker build -t amner .  &&  docker run --rm -p 8000:8000 amner
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src HF_HOME=/tmp/hf
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-serve.txt
# --chown: trained weights are saved readable by their owner only
RUN useradd --create-home app
COPY src ./src
COPY api ./api
COPY web ./web
COPY --chown=app artifacts/tokenizers ./artifacts/tokenizers
COPY --chown=app artifacts/ner/best ./artifacts/ner/best
USER app
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
