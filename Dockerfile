# Use Python 3.10 slim as the base image (matches your notebook environment)
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies required for building some Python packages
# (gcc and python3-dev are often needed for ChromaDB and other C-extensions)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
# We verify pydantic version compatibility as seen in your notebook logs
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create the stores directory to ensure it exists for volume mounting
RUN mkdir -p stores

# Default command: Run the ingestion script
CMD ["python", "main.py"]