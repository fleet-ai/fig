# Supply a published digest as PYTHON_IMAGE when freezing a paper release.
ARG PYTHON_IMAGE=python:3.12.14-slim
FROM ${PYTHON_IMAGE}
WORKDIR /opt/fig
COPY requirements-reproduction.lock ./
RUN python -m pip install --no-cache-dir -r requirements-reproduction.lock
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation .
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1
# No API credentials in this image. The model client runs outside check containers.
