FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app

RUN pip install --no-cache-dir \
    streamlit \
    openai \
    pandas \
    python-dotenv \
    pyyaml \
    tqdm

COPY agent_eval/ ./agent_eval/
COPY card_agent/ ./card_agent/
COPY web_app/ ./web_app/

RUN mkdir -p /app/data

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "web_app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
