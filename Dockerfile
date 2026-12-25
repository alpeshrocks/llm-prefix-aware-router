FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends clang \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY cpp/ cpp/
RUN mkdir -p build && clang++ -std=c++20 -O3 -Wall -Wextra -Werror -shared -fPIC \
    cpp/prefix_router.cpp -o build/libprefixrouter.so

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /app/build/libprefixrouter.so /app/build/libprefixrouter.so
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
ENV PATH="/app/.venv/bin:$PATH"
ENV OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
EXPOSE 8080
ENTRYPOINT ["llm-router"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
