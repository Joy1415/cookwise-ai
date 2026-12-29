# 从一道红烧肉学会 Redis 缓存、限流和压测

先做一个免费实验。你会看到同一问题第一次走完问答流程，第二次跨进程复用回答，第三次被限流。读完以后，应该能从一次请求讲到代码、故障和实测数据。

**阅读顺序**　第一次接触 Redis，先跟着第 1、2、4 章操作。有了直观感受，再看第 3、5 章处理异常，最后用第 6～8 章做性能分析和面试练习。

## 第一章　启动实验环境，看看 Redis 里有什么

Redis 是一个独立运行的服务，多个 Python 进程可以读写同一份数据。你可以把它看作一个支持自动过期的共享字典。缓存用它保存可以重新计算的结果，限流用它保存短时间内的请求次数。食谱原文和 FAISS 索引仍在原来的位置。

### 免费实验准备

在项目根目录打开 PowerShell，先启动 Docker Desktop。以下模拟服务使用真实 HTTP、真实 Redis、模拟模型，**不需要 API Key、食谱或下载模型权重**。安装项目依赖仍需联网和磁盘空间。

~~~powershell
Set-Location "$HOME\Desktop\python\GitHubProjects\cookwise-ai"
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --wait redis
docker compose exec redis redis-cli ping
~~~

看到 `PONG` 表示容器内的 Redis 可以响应。Compose 的默认设置只把端口映射到本机。若 6379 正在使用，先在当前终端执行 `$env:REDIS_PORT="16389"` 再启动，并把下文测试地址的 6379 全部换成 16389。以后执行 Compose 命令也保持相同端口设置。

用一条带 30 秒有效期的实验数据熟悉 Redis。只使用自己的实验键。

~~~powershell
docker compose exec redis redis-cli SET cookwise-lab:lesson hello EX 30
docker compose exec redis redis-cli GET cookwise-lab:lesson
docker compose exec redis redis-cli TTL cookwise-lab:lesson
~~~

第一次读到 `hello`。TTL 是剩余秒数，30 秒后再查，GET 为空，TTL 返回 -2 表示键不存在。-1 表示存在但没有过期时间。程序里的缓存使用前一种带有效期的写法。

### 先跑一遍测试

~~~powershell
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run pytest tests/test_cache.py -v
~~~

看测试名中的 `shared_quota`、`across_web_cli_and_streamlit`、`concurrent_fill` 和 `disconnect_and_recovery`。这四项需要上面的环境变量，否则自动跳过。测试使用独立的随机前缀，无需清空 Redis。普通单元测试不依赖 Redis。

## 第二章　跟着一次请求读懂三层缓存

### 实验一　两次提问，第二次还会生成吗

另开一个项目终端，启动专门的模拟服务。下面每个终端都在项目根目录运行。PowerShell 中的环境变量只对当前窗口和子进程生效。

~~~powershell
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run python -m eval.simulated --port 8101 --limit 60/minute
~~~

浏览器打开 [模拟网页](http://127.0.0.1:8101)，问“红烧肉怎么做”。查看检索详情，**新建对话**后再问一次。也可以在第一个终端运行下面的命令，直接看接口结果。为避免网页刚刚填好的缓存影响实验，命令使用另一道菜。

~~~powershell
$body = [Text.Encoding]::UTF8.GetBytes('{"question":"宫保鸡丁怎么做"}')
function Invoke-CookWiseLab([int]$Port) {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/ask" -ContentType "application/json; charset=utf-8" -Body $body
}
$first = Invoke-CookWiseLab 8101
$second = Invoke-CookWiseLab 8101
$first.stats.cache
$second.stats.cache
$second.answer
docker compose exec redis redis-cli --scan --pattern "cookwise-lab:cache:*"
~~~

如果这道题已经问过，可换一道新菜。预期状态如下。

| 请求 | 回答 answer | 分析 analysis | 检索 retrieval | 实际做了什么 |
|---|---|---|---|---|
| 新问题 | miss | miss | miss | 分析、检索、生成，再保存 |
| 立即重复 | hit | skip | skip | 复用回答和参考食谱 |
| 只有回答过期 | miss | hit | hit | 用检索结果回溯食谱并重新生成 |
| 有对话历史 | skip | skip | hit 或 miss | 重新理解追问，按补全后的条件查检索缓存 |

`hit` 表示查到了，`miss` 表示查过但没有，`skip` 表示跳过这一层。另有 `error` 表示 Redis 操作不可用，`timeout` 表示等待同题计算超时。模拟模型所有请求的 Token 都为零。判断模拟缓存是否生效要看状态和调用次数。

### 为什么先查最后生成的回答

完整答案可以一次省去两次模型调用。仅有分析缓存时，仍需检索和生成。检索缓存保存入选块的父文档 ID、重排分数和排名，程序会重新从当前数据中取回食谱。

~~~mermaid
flowchart TD
    W[网页或 API] --> L{同 IP 还有额度吗}
    L -->|否| R[429]
    L -->|是| H{有对话历史吗}
    C[Streamlit 或 CLI] --> H
    H -->|有| A[结合历史重新分析]
    H -->|无| F{命中完整回答吗}
    F -->|是| O[返回回答和来源]
    F -->|否| Q[查分析缓存，未命中才调用模型]
    Q --> S[查检索缓存，未命中才检索重排]
    A --> S
    S --> T{是否拒答}
    T -->|是| N[直接返回拒答]
    T -->|否| G[回溯食谱，生成并检查引用]
    G --> O
~~~

**读代码时按下面的顺序跳转。**

1. 在 [main.py](../main.py) 查找 `build_knowledge_base`。系统建立知识库时已有索引指纹，缓存沿用它。三个入口都调用同一个类。
2. 看 `ask_question`。每次请求创建新的 `RequestStats` 和 `CacheRequest`。缓存命中会恢复来源与答案，重新统计本次开销。上一次的耗时与 Token 不会算到这一次。
3. 看 `_compute`。查询分析会给出补全后的问题、检索词、路由和过滤条件。实际检索键还包括 Top-K 和是否按菜品去重。搜索词相同却要求不同难度时，不能混用。
4. 看 `complete_stream` 和 `finish`。流式回答要正常迭代结束才能保存。引用必须至少有一个，且菜名都能在上下文中找到。拒答、降级分析得到的回答、无效引用和中途失败的回答不会作为完整答案保存。引用正确仍不足以证明每句话都有依据。
5. 在 [cache.py](../rag_modules/cache.py) 查找 `SharedCache` 和 `CacheRequest`。前者持有连接池和版本，后者只负责当前请求的读写状态和锁。JSON 数据通过结构校验后再使用。

**多轮对话为什么特殊？** 先问红烧肉再追问“没有冰糖呢”，与先问糖醋排骨再追问同一句话，应该得到不同答案。因此带历史的问题会重新分析、生成。两次补全后的检索条件完全一致，才可能共享检索结果。网页和 Streamlit 默认带上历史，演示完整命中要先开新对话，CLI 可以输入“清空”。

### 缓存键怎样区分新旧数据

键的结构是 `前缀:cache:v1:版本摘要:层名:输入摘要`。摘要是把输入转换为固定长度的标识，方便做精确比较。这里没有做语义近似匹配。不同措辞可能查不到完整回答，但改写成相同检索条件时仍可能命中检索缓存。

- 版本摘要包含知识库指纹、模型和关键参数、实际重排状态以及主要提示词。知识库更新后需重新加载或重启各入口，旧版本键自然过期。当前没有运行时文件监听。
- 如果模型文件在原路径被替换、检索代码变更或修改了未纳入指纹的元数据，手动提高 `COOKWISE_CACHE_VERSION` 并重启各实例。若嵌入模型内容改变而名称没变，还需重建原有向量索引。
- 键名使用摘要，值里仍可能有问题、补全后的文本、回答和食谱内容。仅将三个入口接到可信的同一数据范围。未来接入用户私有知识库时，要按权限和用户隔离或禁用共享缓存。

## 第三章　同时有很多请求时会发生什么

假设 8 个请求同时问同一道菜，Redis 里还没有答案。若各自计算，会重复调用 8 次。项目用 Redis 的限时锁让第一个请求先生成，其他请求每隔约 50 毫秒查看结果。拿到锁后还会重读一次，避免前一个请求刚写完就重复工作。

| 常见问题 | 在这里的例子 | 项目做法与边界 |
|---|---|---|
| 缓存穿透 | 反复询问库里没有的菜 | 检索层可以短期保存空结果，API 另有限流。不断变化的新问题仍会消耗资源 |
| 缓存击穿 | 热门答案刚过期，大量人同时问 | 对相同单轮完整回答加锁。默认最多等 5 秒，超时自行计算，等待者不覆盖持锁者的答案 |
| 缓存雪崩 | 大批键同时过期或 Redis 失联 | 各层有效期不同，故障时绕过缓存，API 本地限流。同一批同层键仍可能集中到期，后续可引入随机过期抖动 |

锁默认 120 秒自动失效，避免服务退出后永久占用。流式处理可能在不同工作线程间切换，所以每次请求持有自己的锁对象。锁过期、等待超时或 Redis 失联时仍可能重复生成，不能承诺任何情况下都只执行一次。

~~~powershell
uv run pytest tests/test_cache.py -k concurrent_fill -v
~~~

打开 [测试源码](../tests/test_cache.py) 找到 `test_redis_concurrent_fill_and_expiry`。它让 8 个线程在两个问答对象之间交替请求，检查生成次数之和为 1，再等待回答过期，验证分析与检索仍命中。实验把回答有效期缩短到 1 秒。

## 第四章　两个服务怎样共用额度

先在刚才运行 8101 的窗口按 Ctrl+C 停止模拟服务。接下来开两个窗口，分别运行下面两组命令。每个进程都有独立的 Python 内存，Redis 地址、前缀、限流规则相同。

**窗口 A**

~~~powershell
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run python -m eval.simulated --port 8101
~~~

**窗口 B**

~~~powershell
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run python -m eval.simulated --port 8102
~~~

**发请求的窗口**　继续使用第二章定义了 `Invoke-CookWiseLab` 的 PowerShell。模拟服务默认每分钟 2 次，正式服务默认每分钟 10 次。

~~~powershell
$body = [Text.Encoding]::UTF8.GetBytes('{"question":"可乐鸡翅怎么做"}')
(Invoke-CookWiseLab 8101).stats.cache
(Invoke-CookWiseLab 8102).stats.cache
try { Invoke-CookWiseLab 8101 } catch { [int]$_.Exception.Response.StatusCode }
Invoke-RestMethod http://127.0.0.1:8101/health
~~~

新问题第一次未命中，第二次跨进程命中，第三次得到 429，健康检查仍然成功。重复实验前等待一个完整窗口。访问网页也会消耗同一 IP 的额度。

在 [api.py](../api.py) 搜索 `shared_limit`。SlowAPI 把两个接口安排到同一个 `ask` 范围，在执行问答前检查 IP 的固定窗口计数。第一个请求开始计时，窗口过期后重新计数。只给每台机器一个 Python 字典会让两台机器各放行 2 次。共同使用 Redis 后，两个进程看到同一计数。

固定窗口在边界附近可能短时间放行两批请求。办公网络里多人可能共用出口 IP。正式部署时需核对可信代理配置，后续有登录体系可改用用户额度。Streamlit 和命令行直连核心层，不能靠这两个 API 的限流保护公开的 Streamlit 服务。

## 第五章　让 Redis 暂停，观察降级与恢复

只在自己的实验环境操作。下面停止的是本项目 Compose 中的 Redis。其他连接它的本地程序也会暂时失去缓存。此配置关闭持久化，重启后缓存和限流计数会清空。如果已有服务使用这个容器，改用本章末尾的自动化测试。

保留第 4 章两个模拟 API 进程，在发请求的窗口执行。

~~~powershell
docker compose stop redis
(Invoke-CookWiseLab 8101).stats.cache
(Invoke-CookWiseLab 8101).stats.cache
try { Invoke-CookWiseLab 8101 } catch { [int]$_.Exception.Response.StatusCode }
(Invoke-CookWiseLab 8102).stats.cache
~~~

预期前两次仍返回答案，缓存状态出现 `error`，第三次被本地限流。8102 有独立额度，仍可以接受请求。观察窗口 A 的日志，能看到 SlowAPI 切换到内存及缓存不可用的提示。首次连接失败可能增加一点等待时间。

~~~powershell
docker compose up -d --wait redis
Start-Sleep -Seconds 65
(Invoke-CookWiseLab 8101).stats.cache
(Invoke-CookWiseLab 8102).stats.cache
try { Invoke-CookWiseLab 8101 } catch { [int]$_.Exception.Response.StatusCode }
~~~

等待 65 秒是为了跨过一分钟的计数窗口。恢复后观察第一个问题重新填充、第二个命中、第三次 429。两个 API 都不用重启。缓存失败后暂停尝试约 2 秒，后续请求再试。SlowAPI 则按自己的退避节奏探测，长时间故障后恢复可能稍慢。两套恢复逻辑独立。

**代价**　故障期间有 N 个工作进程时，同一 IP 可能分别获得 N 份本地额度。切换时计数也不会回填。可用性优先适合这里的演示，严格计费环境需要额外预算控制。

不方便停服务时，用下列测试临时让本测试进程的 Redis 连接失败。不会暂停服务器。

~~~powershell
uv run pytest tests/test_cache.py -k disconnect_and_recovery -v -s
~~~

实验结束后在 A、B 两个窗口分别按 Ctrl+C。后面的免费压测自己启动随机端口，不依赖这两个窗口。

## 第六章　跑一次可解释的并发压测

### 先跑小样本，再看完整结果

~~~powershell
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run python -m eval.load_test --requests 20 --concurrency 1 5 --output .cache-demo.json
$report = Get-Content .cache-demo.json -Raw -Encoding UTF8 | ConvertFrom-Json
$report.groups | Format-Table layers,concurrency,success_qps,p50_ms,p95_ms,ttft_p95_ms,errors_pct
$report.groups[-1] | ConvertTo-Json -Depth 5
~~~

要重跑全部五档，在 Redis 运行时执行下面的命令。显式指定输出路径，保留仓库中的原始报告。

~~~powershell
uv run python -m eval.load_test --concurrency 1 5 10 20 50 --requests 60 --output .cache-demo.json
~~~

[压测程序](../eval/load_test.py) 在本机创建真实 HTTP 服务，使用 [模拟模块](../eval/simulated.py) 替代耗时的模型与检索。每一组先预热四道题，再让每五个请求中有一个新问题。普通和流式请求交替发出。每组独立的键前缀避免上一组提前填好缓存。模拟模式会提高实验接口的额度，正式配置保持不变。

| 字段 | 怎样读 |
|---|---|
| concurrency | 在途请求上限。并发 5 表示最多 5 个请求同时等结果 |
| success_qps | 成功请求数除以整组耗时，429 和异常不算成功 |
| p50_ms / p95_ms / p99_ms | 完成整个问答的延迟分位数。60 个结果按升序排列，第 57 个就是 P95 |
| ttft_p95_ms | 仅统计流式请求从发出到首段非空文字的时间。收到 analysis 事件不算出现了文字 |
| status / errors_pct | status 单列 429、超时、SSE 错误。错误百分比不含 429，要同时看两处。收到 HTTP 200 后缺少 done 仍记为失败 |
| cache / hit_rate | 各层命中数除以命中、未命中和等待超时之和。跳过不进分母，没有有效查询时为 null |
| calls | 模拟模块实际执行的次数，已扣除预热。完整答案命中时，内层计为跳过 |
| total_tokens | 服务返回的本次模型用量之和，模拟值为零，真实用量以供应商账单为准 |

**动手读一组数据。** 打开[实测报告](../eval/load_results.md)，对比 5 并发下关闭缓存和三层全开两组。每组 60 次请求，调用 12 次模拟生成，说明有 48 次直接返回。再看 10 并发时的 P95。即使少算了 48 次，仍有 12 个慢请求要做全部工作，且增加了网络访问。单轮数据无法定位是哪一个环节导致变慢。

### 可选的真实模型验证，会产生费用

只在准备好本地数据、模型和密钥，并愿意付费时手动执行。先按 [README](../README.md) 在本机 8000 端口启动真实 API，再开一个窗口执行下面的命令。第一次只发 1 个请求。

~~~powershell
uv run python -m eval.load_test --real --port 8000 --requests 1 --concurrency 1
~~~

默认输出 `eval/load_real.json`，已被 Git 忽略。真实模式只连接本机指定端口。默认 3 个请求，硬上限 10 个、单档最多 3 并发，不预热。单次问答可能调用模型多次，模型客户端也可能重试。请求上限不能保证具体金额。1 个请求只走普通接口，至少发 2 个才包含流式。真实接口沿用自身限流与缓存，请检查报告里的命中情况。

## 第七章　Docker、配置与排错

| 启动方式 | 连接哪个 Redis | 设置位置 |
|---|---|---|
| 模拟服务和集成测试 | 宿主机回环地址 | 当前终端的 `COOKWISE_TEST_REDIS_URL`，测试不会自动加载 .env 里的该项 |
| 本地真实网页、CLI、Streamlit | 宿主机回环地址 | 根目录 .env 中的 `COOKWISE_REDIS_URL=redis://127.0.0.1:6379/0` |
| Compose 内 API 和 Streamlit | 容器网络中的服务名 | [docker-compose.yml](../docker-compose.yml) 自动设置 `redis://redis:6379/0` |

真实服务在未设置 Redis 地址时默认关闭缓存，API 保留本地限流。Docker Compose 默认启用 Redis；离线生成质量评测即便读到地址也会关闭缓存。改配置后重启对应进程，确保每个入口读到一致的配置。

**跨入口实验（首次真实提问可能收费）。** 启动真实网页，浏览器中新建对话提问。收到包含有效引用的完整回答后，5 分钟内用 `uv run python main.py` 在新会话输入相同文字，再用 `uv run streamlit run app.py` 新开对话提问。确认三端实际重排状态、模型、版本、知识库和 Redis 配置一致。查看 CLI 日志中的“缓存状态”与界面详情，完整命中应为 `answer=hit`。若首个回答被拒绝或没有有效引用，后续仍可能发生模型调用。

### 配置速查

以下变量统一加前缀 `COOKWISE_`，例如 `COOKWISE_ANSWER_TTL=0`。详见 [.env.example](../.env.example) 和 [config.py](../config.py)。

| 名称 | 默认值 | 用途 |
|---|---|---|
| REDIS_PREFIX | cookwise | 不同应用或环境隔离；需要共享的实例保持一致 |
| REDIS_TIMEOUT | 0.3 | Redis 连接和套接字操作超时秒数 |
| CACHE_VERSION | 1 | 手动切换缓存版本 |
| ANALYSIS_TTL | 1800 | 分析缓存秒数 |
| RETRIEVAL_TTL | 900 | 检索缓存秒数 |
| ANSWER_TTL | 300 | 完整回答缓存秒数 |
| CACHE_WAIT | 5 | 等同题结果的最长轮询预算，单位秒 |
| RATE_LIMIT | 10/minute | 每个 IP 的普通和流式请求共用额度 |

各层 TTL 设为 0 可跳过对应层。缩短 TTL 只影响之后的写入，想立即隔离已有结果可以同时调整缓存版本。Compose 将 Redis 内存上限设为 128 MB，达到上限时拒绝需要更多内存的写入，避免自动淘汰限流计数。该设置适合本地练习，大规模部署需评估容量并考虑分离缓存和计数服务。

### 常见问题

| 现象 | 从哪里查起 |
|---|---|
| Docker 提示找不到引擎 | 启动 Docker Desktop，等 `docker version` 出现 Server 信息 |
| Redis 能 PONG，脚本却连不上 | 检查 `docker compose port redis 6379`，确认当前终端设置的是测试地址还是应用地址 |
| 反复提问仍然 skip | 清空会话，核对对应 TTL、环境变量和是否重启 |
| 看到 429 | 等待一个窗口，检查是否共用出口 IP。性能实验用独立模拟服务 |
| SSE 有 HTTP 200 但报告失败 | 查是否收到 error 或提前断流，按 X-Request-ID 搜索服务日志 |
| 集成测试显示 skipped | 在运行 pytest 的同一终端设置测试 Redis 地址 |

只用本地实验环境时，结束后可执行 `docker compose stop redis`。不要在有其他应用使用时停服务，也不需要清空全部键。

## 第八章　面试时怎样解释自己的实验

**为什么要做三层，完整答案不就够了吗？** 完整回答命中收益最高，但有效期短。答案过期、分析和检索还有效时，只需重新生成。换一个问法也可能被改写成相同检索词，从而复用检索。“只有回答过期”可以用第 3 章测试演示。

**如何保证不串对话？** 只共享无历史的完整回答和查询分析。追问先根据自己的历史补全，检索层按实际查询条件缓存。这个方案假设所有人访问同一公开食谱库，用户私有数据需要另外做权限隔离。

**为什么不能说吞吐量提升了固定倍数？** 报出实验条件和对照组。5 并发下从 32.48 到 75.24 QPS，工作负载里有 80% 重复题；10 并发时从 55.42 到 52.90。可以证明模拟生成调用减少，无法从中推断真实模型线上容量。

**Redis 故障后，还能保证全局每分钟 10 次吗？** 不能。每个进程保留本地限流，服务仍能回答。恢复后重新共享 Redis 计数。可以用第 5 章实验解释这个可用性选择。

**为什么 HTTP 200 还要看 done？** 流式响应先发送响应头，后续生成仍可能出错。只把收到非空文字并正常收到 done 的请求算作成功，才能避免把半截回答计入吞吐。

**下一次会改进什么？** 先做更长时间、更多轮的可重复实验，把冷请求、命中请求和异常分别统计。观察最慢请求与线程池排队、Redis 往返耗时是否相关，再决定是否调整并发和缓存策略。
