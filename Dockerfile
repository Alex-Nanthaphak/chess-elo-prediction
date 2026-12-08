FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STOCKFISH_PATH=/usr/games/stockfish \
    PATH="/usr/games:${PATH}"

WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    stockfish \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


COPY app.py .
COPY src/ ./src/
COPY assets/ ./assets/
COPY models/ ./models/
COPY .streamlit/ ./.streamlit/

EXPOSE 8000 8501

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]