# Misma versión de Python con la que se guardó el preprocesador
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Dependencias antes que el código: si solo cambia el código, Docker reutiliza esta capa
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
COPY modelos/ modelos/

# No ejecutar la API como root
RUN useradd --create-home appuser
# Carpeta de la base de datos de predicciones (#23): appuser debe poder escribir
RUN mkdir data && chown appuser:appuser data
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health')"

# El servidor puede imponer PORT; en local se usa 8000.
# exec: uvicorn recibe las señales y se para limpiamente.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]