# Dockerfile for Hugging Face Spaces (Docker SDK, free CPU Basic).
# Spaces runs containers as a non-root user with id 1000 and serves port 7860.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /home/user/app

# CPU-only PyTorch first: much smaller and faster to build than the default CUDA wheels.
COPY --chown=user requirements.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements.txt

COPY --chown=user . .
RUN mkdir -p uploads

EXPOSE 7860
# No --reload in production; bind to 0.0.0.0 so the Space can reach the app.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]