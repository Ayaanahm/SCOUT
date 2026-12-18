FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir . && scripts/fetch_data.sh data/supplygraph
EXPOSE 8040
CMD ["scout", "serve", "--host", "0.0.0.0", "--port", "8040"]
