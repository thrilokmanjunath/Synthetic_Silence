FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

LABEL maintainer="Synthetic Silence Research Team"
LABEL description="InfoVoid-GAN: Framework for detecting information voids in generative AI"

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY benchmarks/ ./benchmarks/
COPY setup.py .
COPY README.md .

# Install package in development mode
RUN pip install -e .

# Environment variables
ENV PYTHONPATH=/workspace/src:$PYTHONPATH
ENV CUDA_VISIBLE_DEVICES=0
ENV WANDB_PROJECT=synthetic-silence

# Default command
ENTRYPOINT ["python", "-m", "src.training.trainer"]
CMD ["--config", "configs/base.yaml"]
