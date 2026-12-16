FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_VERBOSITY=error

WORKDIR /app

# Non-root user required cleanly by Hugging Face Spaces
RUN useradd -m -u 1000 user && mkdir -p /app /home/user/.cache/huggingface && chown -R user:user /app /home/user

COPY requirements_hf.txt /app/requirements_hf.txt
RUN pip install --no-cache-dir -r /app/requirements_hf.txt

COPY --chown=user:user app /app/app
COPY --chown=user:user models /app/models
COPY --chown=user:user outputs/champ_7fee.json /app/outputs/champ_7fee.json
COPY --chown=user:user outputs/sert_benchmark.json /app/outputs/sert_benchmark.json
COPY --chown=user:user outputs/atlas_uniprot_full.json /app/outputs/atlas_uniprot_full.json
COPY --chown=user:user data/champ_7fee/7fee_fixed.pdb /app/data/champ_7fee/7fee_fixed.pdb
COPY --chown=user:user data/sert/7LIA.pdb /app/data/sert/7LIA.pdb

USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PATH="/home/user/.local/bin:${PATH}"

EXPOSE 7860

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "7860"]
