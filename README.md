# CookWise AI（知味 AI）

基于检索增强生成（RAG）的智能食谱问答与烹饪助手，支持混合检索、联合查询分析、元数据过滤及流式回答。

## 功能特性

- **Markdown 结构感知分块**：按标题层级切分食谱文档，采用子块检索与父文档回溯策略保证上下文完整。
- **混合检索与 RRF 融合**：结合 FAISS 向量检索与 BM25（`jieba` 中文分词）关键词检索，通过 RRF 算法融合排序。
- **单次 LLM 联合查询分析**：在一次模型调用中完成意图路由、同音错别字纠正与结构化过滤条件提取，并在解析异常时自动降级。
- **双模式交互**：支持命令行交互（`main.py`）和 Streamlit Web 界面（`app.py`），支持流式输出。

## 目录结构

```text
cookwise-ai/
├── rag_modules/                  # RAG 核心模块
│   ├── __init__.py
│   ├── data_preparation.py       # 数据加载、元数据增强与 Markdown 分块
│   ├── index_construction.py     # 向量嵌入与 FAISS 索引构建
│   ├── retrieval_optimization.py # FAISS + BM25 混合检索与 RRF 重排
│   └── generation_integration.py # DeepSeek 集成、查询分析与流式生成
├── data/                         # 本地食谱知识库（默认由 .gitignore 忽略）
│   └── cook/
├── vector_index/                 # 向量索引缓存（首次运行自动生成）
├── tests/                        # 单元测试
├── docs/                         # 项目文档与截图
│   └── images/
├── main.py                       # 命令行入口
├── app.py                        # Streamlit Web 入口
├── config.py                     # 项目配置管理
├── .env.example                  # 环境变量示例
├── .gitignore                    # Git 忽略规则
├── requirements.txt              # Python 依赖列表
├── README.md                     # 项目说明
└── LICENSE                       # 开源许可说明
```

## 快速开始

### 1. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填入你的 DeepSeek API Key：

```powershell
Copy-Item .env.example .env
```

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key
```

### 3. 准备食谱数据

将 Markdown 格式的食谱数据放置于 `data/cook/` 目录下（默认按菜品分类子目录组织，参考 [HowToCook](https://github.com/Anduin2017/HowToCook) 数据结构）。

### 4. 启动应用

命令行交互模式：

```powershell
python main.py
```

Streamlit Web 界面：

```powershell
python -m streamlit run app.py
```

## 如何读懂一次检索

试着问「推荐几道西红柿做的菜」，在回答下展开 **检索详情**：

- **查询分析**：对照原问题、纠错结果、实际检索语句与过滤条件。推荐请求跳过重写，分步指导和一般问答会执行重写。
- **召回与排名**：每行是食谱的一个子块。向量和 BM25 各召回最多 5 个子块，名次从 1 开始。两路分别按 `1 / (60 + 名次)` 计分，未召回贡献 0。相加得到 RRF 分数，它不是置信度。筛选列区分入选、条件不符、超出候选范围和未进 Top-K。
- **阶段耗时**：只展示本轮执行的阶段。流式回答从开始迭代计到输出结束，包含客户端消费时间，不等于首个 Token 延迟。

再展开 **参考食谱**，对照文件相对路径和命中片段。多个子块可能来自同一篇食谱，回溯后按命中次数排序并去重，所以排名第一的子块不一定对应第一道推荐菜。对于生成式回答，来源只列出放入模型上下文的食谱，不代表每句话都经过原文核验。

代码阅读顺序：`main.py` 的 `ask_with_trace()` → `rag_modules/retrieval_optimization.py` 的 `search()` 和 `_rrf_rerank()` → `app.py` 的 `render_trace()`。每个回答有独立的 `QueryTrace`，只保存在当前会话。原 `ask_question()` 接口仍然只返回回答或生成器。

## 运行测试

```powershell
python -m unittest discover -s tests
```

## Acknowledgements

本项目基于以下开源项目进行学习与二次开发：

- [All-in-RAG](https://github.com/datawhalechina/all-in-rag)：提供 RAG 基础架构与技术参考（CC BY-NC-SA 4.0）。
- [HowToCook](https://github.com/Anduin2017/HowToCook)：提供食谱知识库数据来源。

在原有基础上，完成了项目独立化改造、DeepSeek 模型接入、单次调用联合查询分析（路由 + 错别字纠正 + 元数据过滤）、异常降级以及 Streamlit Web 界面封装，并将持续迭代扩展。

## License

本项目衍生自采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可协议的 [All-in-RAG](https://github.com/datawhalechina/all-in-rag)，因此同样遵循 **CC BY-NC-SA 4.0** 协议（署名 - 非商业性使用 - 相同方式共享）。详情见 [LICENSE](./LICENSE)。
