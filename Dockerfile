FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt requirements-voice.txt ./
# Dictée vocale (Whisper) : docker build --build-arg WITH_VOICE=true .
ARG WITH_VOICE=false
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$WITH_VOICE" = "true" ]; then pip install --no-cache-dir -r requirements-voice.txt; fi
COPY backend ./backend
COPY frontend ./frontend
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
