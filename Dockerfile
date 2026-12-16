FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_VERBOSITY=error

WORKDIR /app

# Non-root user for clean container execution
RUN useradd -m -u 1000 user && mkdir -p /app /home/user/.cache && chown -R user:user /app /home/user

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user app /app/app
COPY --chown=user:user download_models.py /app/download_models.py
COPY --chown=user:user launch_app.py /app/launch_app.py
COPY --chown=user:user predict_cli.py /app/predict_cli.py
COPY --chown=user:user outputs/champ_7fee.json /app/outputs/champ_7fee.json
COPY --chown=user:user outputs/sert_benchmark.json /app/outputs/sert_benchmark.json
COPY --chown=user:user outputs/atlas_uniprot_full.json /app/outputs/atlas_uniprot_full.json
COPY --chown=user:user data/champ_7fee/7fee_fixed.pdb /app/data/champ_7fee/7fee_fixed.pdb
COPY --chown=user:user data/sert/7LIA.pdb /app/data/sert/7LIA.pdb
RUN mkdir -p /app/models && python3 /app/download_models.py || true

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

EXPOSE 7860

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "7860"]
