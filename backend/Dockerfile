FROM python:3.12-slim

WORKDIR /app/backend

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY energyiq energyiq

EXPOSE 8000
CMD ["uvicorn", "energyiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
