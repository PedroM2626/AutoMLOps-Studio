# Use a lightweight base image with Python 3.13
FROM python:3.13-slim

# Set the working directory
WORKDIR /app

# Install system dependencies some libraries need (e.g. LightGBM, XGBoost, OpenCV).
# The Java runtime is for H2O AutoML.
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    curl \
    default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY requirements.txt requirements-lite.txt ./

# requirements.txt has every engine; build with
#   --build-arg REQUIREMENTS=requirements-lite.txt
# for a smaller image without AutoGluon, H2O and Lale.
ARG REQUIREMENTS=requirements.txt
# Using --no-cache-dir to reduce image size
RUN pip install --no-cache-dir -r "$REQUIREMENTS"

# Copy the rest of the project
COPY . .

# tini runs as process 1 and collects what a stopped training job leaves behind (H2O's Java)
RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT ["tini", "--"]

# Create a non-root user and directories with minimal required permissions
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --create-home appuser \
    && mkdir -p mlruns data_lake models \
    && chown -R appuser:appgroup /app

USER appuser

# Hugging Face Spaces uses port 7860 by default
EXPOSE 7860

# Streamlit's built-in liveness endpoint (curl is installed above)
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3     CMD curl -fsS http://localhost:7860/_stcore/health || exit 1

# Default command to run Streamlit on the port Hugging Face Spaces expects
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
