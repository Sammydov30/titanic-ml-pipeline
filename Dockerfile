FROM python:3.13-slim

WORKDIR /app

# Install deps first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + data
COPY src/ ./src/
COPY data/ ./data/

# Train the model at build time so the image ships a ready bundle
# (model files are kept out of git — see .gitignore)
RUN python -m src.train

EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
