FROM apache/airflow:2.8.0-python3.11

# scikit-surprise is compiled from source
USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

USER airflow
# Official Airflow constraints keep the web UI's dependencies compatible. The
# docker and numpy pins are dropped: mlflow 2.9.2 needs docker<7, the project numpy 1.26.
RUN curl -sSfL https://raw.githubusercontent.com/apache/airflow/constraints-2.8.0/constraints-3.11.txt \
      | grep -vE "^(docker|numpy)==" > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt "apache-airflow==2.8.0" "numpy==1.26.2" "cython<3.1" joblib \
    && pip install --no-cache-dir --no-build-isolation -c /tmp/constraints.txt "scikit-surprise==1.1.3" \
    && pip install --no-cache-dir -c /tmp/constraints.txt "apache-airflow==2.8.0" "mlflow==2.9.2" matplotlib "numpy==1.26.2"
