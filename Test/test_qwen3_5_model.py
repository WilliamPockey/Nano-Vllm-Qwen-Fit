"""Qwen3.5-0.8B 文本侧验证脚本。

三种模式（可分开跑，互不依赖）：

  --layer   单层 attention 对拍：nano-vllm 的 Qwen3_5Attention vs HF 的 Qwen3_5Attention，
            随机权重、不需要 checkpoint。专门验证最容易写错的几处：
              * q_proj 双宽输出的 per-head [q|gate] 交错切分
              * gate 的 sigmoid 位置（attention 之后、o_proj 之前）
              * q_norm/k_norm 用 GemmaRMSNorm 且在 rope 之前
              * partial rotary（只旋转前 rotary_dim 维）
              * 纯文本时 MRoPE 退化为普通 1D rope（顺带验证这个假设）
            附带验证 nano 的 rope 表与 HF 的 MRoPE 现算结果一致。

  --smoke   真实权重冒烟：只要求"能加载 + 能生成"。
            一次性验证 config 展平、权重前缀映射、packed 融合（q/k/v→qkv、gate/up）、
            skip_prefixes（mtp./model.visual.）、双轨缓存分配、引擎接线、warmup。
            不比较数值，只看是否跑通并打印输出。

  --parity  真实权重数值对拍：nano-vllm 贪心生成 vs HF 贪心生成，逐 token 比较。
            这是"文本侧没问题"的判据。

用法（在项目根目录）：
    python Test/test_qwen3_5_model.py --layer
    python Test/test_qwen3_5_model.py --smoke  --model /path/to/Qwen3.5-0.8B
    python Test/test_qwen3_5_model.py --parity --model /path/to/Qwen3.5-0.8B --max-new-tokens 32

模型路径也可用环境变量 QWEN35_PATH 提供。

依赖：transformers >= 4.57（需要 Qwen3_5 的 config/模型类）、flash-attn、CUDA。
"""
import argparse
import os
import sys
import traceback

import torch


# --------------------------------------------------------------------------- #
# 公共工具
# --------------------------------------------------------------------------- #
def _init_dist_once():
    """nano-vllm 的层在 __init__ 里会调 dist.get_world_size()，单卡也要先建组。"""
    import torch.distributed as dist
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29531")
        dist.init_process_group("gloo", world_size=1, rank=0)


def _import_hf():
    """返回 (TextConfig, Attention, TextRotaryEmbedding, ForConditionalGeneration)。"""
    try:
        from transformers import Qwen3_5TextConfig
    except ImportError:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Attention,
        Qwen3_5TextRotaryEmbedding,
    )
    try:
        from transformers import Qwen3_5ForConditionalGeneration
    except ImportError:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    return Qwen3_5TextConfig, Qwen3_5Attention, Qwen3_5TextRotaryEmbedding, Qwen3_5ForConditionalGeneration


def _report(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def _force_eager(model):
    """nemotron: 让 HF 走 eager 实现，避免 sdpa/flash 对 mask 形态的要求不同。"""
    for obj in (model, getattr(model, "config", None)):
        if obj is None:
            continue
        try:
            obj._attn_implementation = "eager"
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 模式 1：单层 attention 对拍（无需 checkpoint）
# --------------------------------------------------------------------------- #
def run_layer_test():
    print("=" * 78)
    print("[layer] Qwen3_5Attention: nano-vllm vs HF（随机权重, bf16）")
    print("=" * 78)

    _init_dist_once()
    TextConfig, HfAttn, HfRotary, _ = _import_hf()
    from nanovllm.layers.attention import Attention  # noqa: F401  (确保依赖可导入)
    from nanovllm.models.qwen3_5 import Qwen3_5Attention
    from nanovllm.utils.context import set_context, reset_context

    torch.manual_seed(0)
    dtype = torch.bfloat16
    device = "cuda"
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)

    # head_dim=64, partial=0.25 → rotary_dim=16 → half=8 → mrope_section 需和为 8
    head_dim, partial = 64, 0.25
    rotary_dim = int(head_dim * partial)
    half = rotary_dim // 2
    cfg = TextConfig(
        vocab_size=256, hidden_size=512, intermediate_size=1024,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
        head_dim=head_dim, rms_norm_eps=1e-6, attention_bias=False,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": partial,
            "mrope_section": [3, 3, 2],      # 和为 half=8
            "mrope_interleaved": True,
        },
    )

    hf = HfAttn(cfg, layer_idx=0).eval()
    _force_eager(hf)
    ours = Qwen3_5Attention(cfg, layer_idx=0).eval()

    # ---- 权重搬运：HF 分离 q/k/v_proj → nano 的 fused qkv_proj ----
    # HF 的 q_proj 行序本身就是 per-head [q(256)|gate(256)] 交错，直接按行拼接
    sd = hf.state_dict()
    fused = torch.cat([sd["q_proj.weight"], sd["k_proj.weight"], sd["v_proj.weight"]], dim=0)
    own_sd = {k: v for k, v in sd.items() if not k.startswith(("q_proj.", "k_proj.", "v_proj."))}
    own_sd["qkv_proj.weight"] = fused
    missing, unexpected = ours.load_state_dict(own_sd, strict=False)
    if unexpected:
        print(f"  [warn] unexpected keys: {unexpected}")
    if missing:
        print(f"  [warn] missing keys: {missing}")
    _report("权重搬运（q/k/v → fused qkv_proj）", not unexpected)

    # ---- 前向（一次算完 L 个 token，causal） ----
    L = 64
    x = (torch.randn(1, L, cfg.hidden_size) * 0.1).to(dtype)

    set_context(True,
                cu_seqlens_q=torch.tensor([0, L], dtype=torch.int32, device=device),
                cu_seqlens_k=torch.tensor([0, L], dtype=torch.int32, device=device),
                max_seqlen_q=L, max_seqlen_k=L,
                slot_mapping=torch.full((L,), -1, dtype=torch.int32, device=device),
                block_tables=None)
    with torch.no_grad():
        y_ours = ours(torch.arange(L, device=device), x[0])       # [L, hidden]
    reset_context()

    # HF：rope 是独立模块（在 Qwen3_5TextModel 上，不在 Attention 里）
    rot = HfRotary(config=cfg).to(device)
    position_ids = torch.arange(L, device=device)[None, :]          # 2D → 内部展开成 3 路
    with torch.no_grad():
        pos_emb = rot(x, position_ids)
        # 因果 mask：上三角 -inf（additive），可广播到 (B, heads, L, L)
        mask = torch.full((L, L), float("-inf"), device=device, dtype=dtype).triu(1)[None, None]
        y_hf, _ = hf(hidden_states=x, position_embeddings=pos_emb, attention_mask=mask,
                     past_key_values=None)

    y_hf = y_hf[0]
    diff = (y_hf.float() - y_ours.float()).abs()
    max_diff = diff.max().item()
    scale = max(y_hf.float().abs().max().item(), 1e-6)

    print(f"  输出形状  nano={tuple(y_ours.shape)}  hf={tuple(y_hf.shape)}")
    print(f"  max|Δ|={max_diff:.4e}  mean|Δ|={diff.mean().item():.4e}  相对={max_diff / scale:.2e}")
    ok_shape = tuple(y_ours.shape) == tuple(y_hf.shape)
    ok_val = max_diff < 3e-2        # bf16 flash-attn vs eager，3e-2 合理
    _report("形状一致", ok_shape)
    _report("数值一致（bf16, atol=3e-2）", ok_val)

    # ---- 附带：纯文本时 MRoPE == 普通 1D rope ----
    from nanovllm.layers.rotary_embedding import get_rope
    ours_rope = get_rope(head_dim, rotary_dim, 4096, 10000.0)
    cos_ours, sin_ours = ours_rope.cos_sin_cache[torch.arange(L, device=device)].chunk(2, dim=-1)
    cos_ours = cos_ours.squeeze(1)      # [L, half]
    sin_ours = sin_ours.squeeze(1)

    cos_hf, sin_hf = pos_emb
    if cos_hf.dim() == 4:               # (3, 1, L, dim) → 取 T 路
        cos_hf, sin_hf = cos_hf[0], sin_hf[0]
    cos_hf = cos_hf[0, :, :half]        # (1, L, 2*half) → (L, half)
    sin_hf = sin_hf[0, :, :half]

    d_cos = (cos_ours.float() - cos_hf.float()).abs().max().item()
    d_sin = (sin_ours.float() - sin_hf.float()).abs().max().item()
    print(f"  rope  max|Δcos|={d_cos:.3e}  max|Δsin|={d_sin:.3e}")
    ok_rope = d_cos < 2e-3 and d_sin < 2e-3
    _report("纯文本 MRoPE 退化为 1D rope", ok_rope)

    print()
    return ok_shape and ok_val and ok_rope


# --------------------------------------------------------------------------- #
# 模式 2/3：真实权重
# --------------------------------------------------------------------------- #
def _chat_prompt(tokenizer, text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _nano_generate(model_path, prompt, max_new_tokens, gpu_mem):
    from nanovllm import LLM, SamplingParams

    llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1,
              gpu_memory_utilization=gpu_mem, max_model_len=4096)
    cfg = llm.model_runner.config
    print(f"  nano: is_hybrid={cfg.is_hybrid} num_gdn_slots={cfg.num_gdn_slots} "
          f"num_kvcache_blocks={cfg.num_kvcache_blocks} max_num_batched_tokens={cfg.max_num_batched_tokens}")
    # temperature 极小 → softmax 近似 one-hot → 等价贪心；ignore_eos 保证长度可比
    sp = SamplingParams(temperature=1e-6, max_tokens=max_new_tokens, ignore_eos=True)
    out = llm.generate([prompt], sp, use_tqdm=False)[0]
    llm.exit()
    del llm
    torch.cuda.empty_cache()
    return list(out["token_ids"]), out["text"]


def _load_hf_conditional(model_path, device):
    _, _, _, CondGen = _import_hf()
    last_err = None
    for kw in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}, {}):
        try:
            model = CondGen.from_pretrained(model_path, low_cpu_mem_usage=True, **kw)
            break
        except TypeError as e:      # 参数名不匹配的版本差异
            last_err = e
    else:
        raise last_err
    model = model.to(device).eval()
    _force_eager(model)
    return model


def _hf_generate(model_path, prompt, max_new_tokens, device):
    """手工 argmax 贪心，不用 model.generate。

    transformers 5.15.1 的 generate 在 Qwen3.5 这类混合模型（GDN + full attention）上
    增量 cache 路径与全长前向不一致：实测同一前缀下 argmax 相差 5.75 个 logit，
    会让 --parity 误报分歧。这里每步 use_cache=False 全长前向，作为独立参考。
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = _load_hf_conditional(model_path, device)

    enc = tok(prompt, return_tensors="pt").to(device)
    ids = enc["input_ids"].clone()
    new_ids = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            nxt = int(logits.argmax())
            new_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=ids.dtype, device=ids.device)], dim=1)
    text = tok.decode(new_ids, skip_special_tokens=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return new_ids, text


def run_real(model_path, max_new_tokens, gpu_mem, do_parity):
    mode = "parity" if do_parity else "smoke"
    print("=" * 78)
    print(f"[{mode}] Qwen3.5-0.8B 真实权重: {model_path}")
    print("=" * 78)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    prompt = _chat_prompt(tok, "用一句话介绍你自己。")
    print(f"  prompt = {prompt!r}\n")

    try:
        nano_ids, nano_text = _nano_generate(model_path, prompt, max_new_tokens, gpu_mem)
        print(f"  nano 输出: {nano_text!r}")
        print(f"  nano ids : {nano_ids[:16]}{' ...' if len(nano_ids) > 16 else ''}")
        _report("nano-vllm 加载并生成", True)
    except Exception:
        print("\n  nano-vllm 失败：")
        traceback.print_exc()
        _report("nano-vllm 加载并生成", False)
        return False

    if not do_parity:
        print("\n[smoke] 冒烟通过（加载/前向/采样全链路无异常）。要比较数值请加 --parity")
        return True

    print()
    try:
        hf_ids, hf_text = _hf_generate(model_path, prompt, max_new_tokens, "cuda")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  [warn] 显存不足，HF 改用 CPU 推理（较慢）")
        hf_ids, hf_text = _hf_generate(model_path, prompt, max_new_tokens, "cpu")
    except Exception:
        print("\n  HF 失败：")
        traceback.print_exc()
        _report("HF 加载并生成", False)
        return False

    print(f"  hf   输出: {hf_text!r}")
    print(f"  hf   ids : {hf_ids[:16]}{' ...' if len(hf_ids) > 16 else ''}")

    n = min(len(nano_ids), len(hf_ids))
    first_bad = next((i for i in range(n) if nano_ids[i] != hf_ids[i]), None)
    if first_bad is None:
        print(f"\n  前 {n} 个 token 完全一致")
    else:
        ctx = max(0, first_bad - 3)
        print(f"\n  第 {first_bad} 个 token 起分歧")
        print(f"    nano: {nano_ids[ctx:first_bad + 4]}")
        print(f"    hf  : {hf_ids[ctx:first_bad + 4]}")
    ok = first_bad is None
    _report(f"贪心 token 逐位一致（前 {n}）", ok)
    print()
    return ok


def main():
    ap = argparse.ArgumentParser(description="Qwen3.5-0.8B 文本侧验证")
    ap.add_argument("--layer", action="store_true", help="单层 attention 对拍（无需 checkpoint）")
    ap.add_argument("--smoke", action="store_true", help="真实权重冒烟（只验证能跑通）")
    ap.add_argument("--parity", action="store_true", help="真实权重贪心对拍")
    ap.add_argument("--model", default=os.environ.get("QWEN35_PATH", ""), help="模型目录")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="nano-vllm 的显存占用比例")
    args = ap.parse_args()

    if not (args.layer or args.smoke or args.parity):
        args.layer = True
        print("[info] 未指定模式，默认跑 --layer\n")

    ok = True
    if args.layer:
        ok = run_layer_test() and ok

    if args.smoke or args.parity:
        if not args.model:
            print("[error] --smoke/--parity 需要 --model 或环境变量 QWEN35_PATH")
            sys.exit(2)
        if not os.path.isdir(args.model):
            print(f"[error] 模型目录不存在: {args.model}")
            sys.exit(2)
        ok = run_real(args.model, args.max_new_tokens, args.gpu_mem, args.parity) and ok

    print("=" * 78)
    print("RESULT:", "ALL PASSED" if ok else "FAILED")
    print("=" * 78)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
