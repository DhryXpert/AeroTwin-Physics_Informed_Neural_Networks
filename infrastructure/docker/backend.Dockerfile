FROM python:3.11-slim

WORKDIR /app

# Install CPU PyTorch and backend requirements without bundling checkpoints
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY scientific-ml/src /app/scientific-ml/src
COPY backend/app /app/backend/app

ENV PYTHONPATH=/app/backend:/app/scientific-ml/src
ENV AEROTWIN_ARTIFACTS_ROOT=/app/artifacts/AeroTwin_Artifacts
ENV DDE_BACKEND=pytorch

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
