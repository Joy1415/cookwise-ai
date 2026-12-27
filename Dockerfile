FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app/.cache
WORKDIR /app
USER app

# 先只复制依赖声明再安装，代码改动时可以复用这一层的缓存，不必重装依赖
COPY --chown=app:app pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

COPY --chown=app:app . .

# 食谱数据、模型和向量索引通过 volume 挂载（见 docker-compose.yml），不打进镜像
EXPOSE 8000 8501

# 启动时要加载嵌入模型、重排模型和索引，给足 start-period
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
