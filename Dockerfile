# Entorno para correr las pruebas, la estadística y el libro en CPU.
#
#   docker build -t proyecto-dl .
#   docker run --rm proyecto-dl                                   # pruebas
#   docker run --rm -v "$PWD/datos:/proyecto/datos" proyecto-dl python3 src/prueba_humo.py
#
# El panel no viene en la imagen: se monta en /proyecto/datos (ver src/armado_panel/README.md).
# Las corridas con GPU se hicieron en Colab; esta imagen no las reproduce en tiempo razonable.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /proyecto

COPY requirements.txt .
RUN python -m pip install "torch==$(grep -E '^torch==' requirements.txt | cut -d= -f3)" \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.txt pytest==9.2.0

COPY . .
RUN if [ -f requirements-app.txt ]; then python -m pip install -r requirements-app.txt; fi

CMD ["sh", "-c", "for d in $(find . -type d -name pruebas | sort); do python -m pytest -q $d || exit 1; done"]
