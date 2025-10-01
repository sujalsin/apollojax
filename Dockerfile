# Multi-stage Dockerfile for JAX-Accelerated DQN Agent
# Stage 1: Development environment with all dependencies
FROM python:3.11-slim as development

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    swig \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create necessary directories
RUN mkdir -p checkpoints logs

# Set environment variables
ENV PYTHONPATH=/app

# Default command for development
CMD ["python", "scripts/baseline.py"]

# Stage 2: Training environment
FROM development as training

# Set environment variables for training
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=""

# Training command
CMD ["python", "scripts/train.py"]

# Stage 3: Evaluation environment (lightweight)
FROM python:3.11-slim as evaluation

# Install minimal dependencies for evaluation
RUN pip install --no-cache-dir \
    jax>=0.4.20 \
    jaxlib>=0.4.20 \
    flax>=0.7.5 \
    optax>=0.1.7 \
    gymnasium>=0.29.1 \
    numpy>=1.24.0 \
    imageio>=2.31.0 \
    imageio-ffmpeg>=0.4.9 \
    orbax-checkpoint>=0.4.0

# Set working directory
WORKDIR /app

# Copy only necessary files for evaluation
COPY src/ ./src/
COPY scripts/evaluate.py .
COPY checkpoints/ ./checkpoints/

# Set environment variables
ENV PYTHONPATH=/app

# Evaluation command
CMD ["python", "scripts/evaluate.py"]
