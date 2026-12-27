FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先单独装 CPU 版 torch：默认的 CUDA 版有好几个 GB，CPU 推理用不上
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 先复制 requirements 再安装，代码改动时可以复用这一层的缓存，不必重装依赖
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# 食谱数据、模型和向量索引通过 volume 挂载（见 docker-compose.yml），不打进镜像
EXPOSE 8000 8501

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
