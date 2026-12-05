FROM python:3.11-slim

# Install system dependencies (Tesseract OCR)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (for Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .
RUN pip install --no-cache-dir -e .

# Create directories
RUN mkdir -p uploads chroma_data

# Expose ports: 8000 (FastAPI) and 8501 (Streamlit)
EXPOSE 8000 8501

# Default: start the API server
CMD ["uvicorn", "doclens.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
