<p align="center">
<img width="300" src="assets/logo.png">
</p>

# Nano-Vllm-Qwen-Fit

本项目源自 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，是在其基础上修改而来的分支。感谢原作者 [GeeeekExplorer](https://github.com/GeeeekExplorer) 的优秀工作！

本项目保留了原项目的核心能力：轻量、易读的 vLLM 离线推理实现（约 1,200 行 Python 代码），以及 Prefix Caching、Tensor Parallelism、Torch Compile、CUDA Graph 等优化，推理速度与 vLLM 相当。

## 📝 更新日志

### v1.7 (2026-11-26)

- **新增文件**：
  - `Test/test_gdn_layer.py` - GDNAttention与HF Qwen3_5GatedDeltaNet数值对拍
  - `Test/test_qwen3_5_model.py` - Qwen3.5-0.8B文本侧验证
- **修改文件**：
  - `engine/llm_engine.py` - `exit()` 增加幂等守卫，避免atexit二次调用抛AttributeError
  - `pyproject.toml` - transformers最低版本提升到4.57（Qwen3_5 模型类所需）

### v1.6 (2026-11-14)

- **新增文件**：
  - `models/qwen3_5.py` - Qwen3.5-0.8B文本侧模型实现
- **修改文件**：
  - `models/models.py` - 注册 `qwen3_5` 与 `qwen3_5_text`

### v1.5 (2026-11-11)

- **修改文件**：
  - `engine/model_runner.py` - 实现Qwen3.5双轨缓存（KV池按6个attention层创建 + GDN状态池）及槽位注入
  - `layers/gdn_attention.py` - 支持GQA头展开，槽位改读context的CPU list
  - `utils/loader.py` - 增加skip_prefixes参数，跳过mtp与视觉塔权重
  - `engine/scheduler.py` - 补充is_hybrid初始化

### v1.4 (2026-09-13)

- **新增文件**：
  - `config.py` - 支持Qwen3.5-0.8B的复合Config读取
  - `utils/context.py` - 增加GDN缓存所需字段
  - `engine/sequence.py` - 增加GDN_slot字段
  - `engine/block_manager.py` - 支持Qwen3.5-0.8B的关闭Prefix缓存复用
  - `engine/scheduler.py` - 增加GDN_Slot分配与释放

### v1.3 (2026-09-05)

- **修改文件**：
  - `layers/linear.py` - 适配Qwen3.5-0.8B的q_gate权重加载
- **新增文件**：
  - `layers/gdn_attention.py` - Qwen3.5-0.8B的GDNAttention模块及具体的Gated Delta Rule(!!!模块暂未实现并行，待优化!!!)

### v1.2 (2026-09-01)

- **修改文件**：
  - `layers/layernorm.py` - 适配Qwen3.5-0.8B的GemmaRMSNorm和RMSNormGated
  - `layers/rotary_embedding.py` - 适配Qwen3.5-0.8B的部分位置编码与MRoPE

### v1.1 (2026-08-26)

- **新增模型支持**：添加了 `Qwen3-30B-A3B` 模型的支持
- **新增文件**：
  - `models/models.py` - 模型注册与加载逻辑
  - `models/qwen3_moe.py` - Qwen3 MoE 架构实现
- **修改文件**：
  - `engine/model_runner.py` - 适配新模型的推理引擎

### v1.0

- 初始版本，基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支

## 🚧 开发中的新特性

- [ ] **新模型支持**
  - [x] Qwen3-30B-A3B
  - [ ] Qwen3.5-0.8B
    - [x] 文本侧（GDN + 全注意力混合）
    - [ ] 视觉塔（多模态输入）
- [ ] **分布式支持**
- [ ] **支持 LoRA 加载**

## Installation

直接从本仓库安装：

```bash
pip install git+https://github.com/WilliamPockey/Nano-Vllm-Qwen-Fit.git
```

或克隆后本地安装：

```bash
git clone git@github.com:WilliamPockey/Nano-Vllm-Qwen-Fit.git
cd Nano-Vllm-Qwen-Fit
pip install .
```

## Quick Start

下载模型权重（以 Qwen3-0.6B 为例）：

```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

用法参见 `example.py`。API 与 vLLM 接口保持一致，仅 `LLM.generate` 方法略有差异：

```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```
