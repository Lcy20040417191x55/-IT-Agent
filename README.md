<!-- 项目说明：介绍校园投影仪排障流程、Windows 本地安装、演示与验证方法。 -->
# 校园 IT 自助排障 Agent

一个在本机运行的命令行助手。老师或学生输入投影仪型号和故障现象，助手根据手册给出排查步骤，并标明章节和页码。支持 `BENQ-MX560` 和 `EPSON-CB-X49`，共 25 个手册片段。

例如，输入 `MX560 遥控器怎么按都没反应`，可以查到电池、遮挡和操作距离的检查方法，出处为明基用户手册第 46 页。若仍未解决，可以继续补充现象，或输入 `转人工` 创建**本地模拟工单**。工单不会发送给学校。

## 快速开始

以下命令在项目根目录的 Windows PowerShell 中运行。开发环境为 Python 3.13.14。已经安装依赖、完成入库且本地 Ollama 正在运行时，直接执行 `python scripts/agent.py` 即可。

### 1. 安装 Python 依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

如果 PowerShell 不允许激活脚本，可将后续命令中的 `python` 替换为 `.\.venv\Scripts\python.exe`。功能测试使用内存 Chroma、固定向量、模拟模型回复和临时工单目录，无需启动 Ollama 或构建正式索引。

### 2. 构建索引并试查python scripts/agent.py

```powershell
$env:MANUAL_EMBEDDING = 'bge'
python scripts/ingest.py ingest
python scripts/ingest.py search '遥控器怎么按都没反应' BENQ-MX560 -k 1
```

首次入库需要联网下载 `Xenova/bge-small-zh-v1.5` 的分词器和 ONNX 模型。当前手册应生成 25 个片段，示例查询应命中《遥控器失效，按键没反应》。只做检索和评估时，不需要安装 Ollama。

### 3. 启动问答

单独安装并启动 Ollama。先用 `ollama list` 检查本地模型；如果没有 `qwen2.5:7b`，运行 `ollama pull qwen2.5:7b`。如本地服务未启动，可在另一个终端运行 `ollama serve`。

```powershell
python scripts/ask.py 'HDMI 放视频有画面没声音怎么办' EPSON-CB-X49
python scripts/agent.py
```

第一条命令进行单轮问答，第二条启动交互式排障。可以按下面的顺序演示：

| 输入 | 预期行为 |
| --- | --- |
| `投影仪接上电脑没画面` | 追问型号 |
| `MX560` | 按型号检索并给出建议和出处 |
| `未解决` | 追问已尝试的步骤或新现象 |
| `现在有画面了，但是字很模糊` | 保留型号，重新检索并给出第二轮建议 |
| `已解决` | 结束对话 |

在反馈时输入 `转人工`，或两轮仍未解决，助手会询问楼栋和教室。核对预览后，只有输入 `确认` 才会写入 `tickets/IT-*.json`，其他输入取消。输入 `退出` 可随时结束会话。对话状态仅在本次运行中保留，已保存的工单不会随退出清除。

## 实现与数据

| 文件 | 职责 |
| --- | --- |
| [scripts/ingest.py](scripts/ingest.py) | 按章节切分，向量化后写入 Chroma 的 `manuals` 集合，按型号过滤并按余弦相似度排序 |
| [scripts/ask.py](scripts/ask.py) | 将前三个候选片段交给本地 Qwen，校验模型选择的片段编号，再从原文附上出处 |
| [scripts/agent.py](scripts/agent.py) | 使用 LangGraph 暂停和恢复对话，根据用户反馈决定继续、结束或预览工单 |
| [scripts/tickets.py](scripts/tickets.py) | 用户确认后由流程调用 LangChain 工具，将模拟工单保存为 JSON |
| [scripts/evaluate.py](scripts/evaluate.py) | 对照固定测试集统计命中率、片段归属和耗时，打印前三条都未命中的案例 |

入库只读取 `data/` 直属的 UTF-8 `.txt` 文件，文件名去掉扩展名即型号。每章用 `# 标题` 单独起行，正文末尾写 `出处：用户手册第 46 页。` 这样的原始页码信息。可参考 [明基手册](data/BENQ-MX560.txt) 和 [爱普生手册](data/EPSON-CB-X49.txt)。新增或修改手册后重新入库；若章节标题有变，同步更新评估集中的 `expected_chapter`。

## 检索评估

[评估集](tests/eval_cases.json) 包含 30 条模拟校园提问，覆盖 25 个章节。若正确章节排在第一位，计入 Hit@1；排在前三位，计入 Hit@3。两组实验共用手册、切分规则、型号过滤和问题集。

| 模型 | 索引目录 | Hit@1 | Hit@3 |
| --- | --- | ---: | ---: |
| MiniLM（对照） | `chroma_db/` | 6/30（20.00%） | 18/30（60.00%） |
| BGE 中文模型（默认） | `chroma_db_bge/` | 22/30（73.33%） | 28/30（93.33%） |

```powershell
# 首次使用 MiniLM 也需要下载模型并建立独立索引
$env:MANUAL_EMBEDDING = 'minilm'
python scripts/ingest.py ingest
python scripts/evaluate.py

# 切回默认模型，使用快速开始中建立的索引
$env:MANUAL_EMBEDDING = 'bge'
python scripts/evaluate.py
```

这些数字只衡量这批模拟问题的章节检索结果，不能视为答案正确率或真实报修解决率。当前 BGE 未命中的两题是机身开关无反应（E13）和计时电池提醒（E17）。

## 提交前检查

仓库保留代码、清洗后的手册和评估集，不需要提交原始 PDF、本地模型索引、虚拟环境或工单。发布前检查待提交文件中是否包含真实教室、人员信息或未经授权公开的资料。
