# Monitoring dashboard image. Mount the runs/ folder that holds evals.db.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY evalkit ./evalkit
COPY dashboard ./dashboard
COPY datasets ./datasets
COPY baselines ./baselines
ENV EVAL_DB=/app/runs/evals.db
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
