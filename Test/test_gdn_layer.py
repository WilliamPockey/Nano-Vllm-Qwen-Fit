# 对应文件: tests/test_gdn_layer.py —— 新建（Phase E.1 第一步）
# GDNAttention（nano 版）与 HF transformers Qwen3_5GatedDeltaNet 的数值对拍。
# 不依赖引擎、不依赖 checkpoint：随机权重 → 拷贝到 nano 层，纯前向比较。
# 覆盖：
#   A. 单序列 prefill(130) + 8 步 decode（fp32 严格 / bf16 宽松）
#      （tiny config 用 num_v=8/num_k=4，顺带验证 GQA repeat_interleave 分支）
#   B. chunked prefill（100+30）与非切分（130）一致 —— nano 自对拍，验证跨 chunk 状态续算
#   C. 双序列 packed prefill + 批量 decode —— 验证 slot 隔离
# 运行：python tests/test_gdn_layer.py [--no-bf16]
# 依赖：transformers 需带 Qwen3_5 支持（>= 4.57 / 5.x，即 Plan 建议的版本）；建议 CUDA。
import argparse
import os
import sys

import torch
import torch.distributed as dist

# ---------- 环境准备（模仿 model_runner 的构建期设定） ----------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29513")
dist.init_process_group("gloo", world_size=1, rank=0)

from nanovllm.layers.gdn_attention import GDNAttention
from nanovllm.utils.context import set_context, reset_context

try:
    try:
        from transformers import Qwen3_5TextConfig as _Cfg
    except ImportError:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig as _Cfg
    try:
        from transformers import Qwen3_5GatedDeltaNet
    except ImportError:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
    from transformers import DynamicCache
except ImportError as e:
    print(f"[skip] transformers 无 Qwen3_5 支持（{e}）。需要 transformers >= 4.57/5.x")
    sys.exit(1)


def make_tiny_config():
    return _Cfg(
        vocab_size=256, hidden_size=512, intermediate_size=1024,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        linear_num_key_heads=4, linear_num_value_heads=8,
        linear_key_head_dim=64, linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
    )


def new_cache(cfg):
    try:
        return DynamicCache(config=cfg)
    except TypeError:      # 旧版 transformers 的 DynamicCache 不吃 config
        return DynamicCache()


def build_pair(cfg, dtype):
    """HF 参考层 + nano 层（同权重拷贝）。返回 (hf, ours)。"""
    torch.set_default_dtype(dtype)
    torch.set_default_device(DEVICE)
    hf = Qwen3_5GatedDeltaNet(cfg, 0).eval()
    ours = GDNAttention(
        hidden_size=cfg.hidden_size,
        num_k_heads=cfg.linear_num_key_heads, num_v_heads=cfg.linear_num_value_heads,
        head_k_dim=cfg.linear_key_head_dim, head_v_dim=cfg.linear_value_head_dim,
        conv_kernel_size=cfg.linear_conv_kernel_dim, rms_norm_eps=cfg.rms_norm_eps,
    ).eval()
    missing, unexpected = ours.load_state_dict(hf.state_dict(), strict=False)
    assert not unexpected, f"unexpected HF keys: {unexpected}"
    # GDNAttention 的 conv_pool/ssm_pool 是普通属性（非 Parameter/buffer），
    # load_state_dict 报 missing 是预期内的，下面手动挂池
    conv_dim = ours.conv_dim
    ours.conv_pool = torch.zeros(4, conv_dim, cfg.linear_conv_kernel_dim - 1)
    ours.ssm_pool = torch.zeros(4, cfg.linear_num_value_heads,
                                cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                dtype=torch.float32)
    return hf, ours


def nano_prefill(ours, seq_chunks, slots, has_initial_first):
    """seq_chunks: list[list[[1,L,hidden]]]（每序列若干 chunk）。
    返回最后一序列所有 chunk 输出按 token 顺序拼接的结果 [sum(L), value_dim]。"""
    y = None
    for chunks, slot, hi in zip(seq_chunks, slots, has_initial_first):
        outs = []
        for ci, chunk in enumerate(chunks):
            L = chunk.size(1)
            has_init = hi if ci == 0 else True
            set_context(True, gdn_slots=torch.tensor([slot], dtype=torch.int32, device=DEVICE),
                        gdn_slots_cpu=[slot], gdn_has_initial=[has_init], gdn_cu_seqlens=[0, L])
            with torch.no_grad():
                outs.append(ours(chunk[0]))
            reset_context()
        y = torch.cat(outs, dim=0)
    return y


def nano_decode_packed(ours, x_packed, slots):
    """x_packed: [B, hidden]；slots: list[int] 与 B 对应。返回 [B, value_dim]。"""
    set_context(False, gdn_slots=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
                gdn_slots_cpu=slots)
    with torch.no_grad():
        y = ours(x_packed)
    reset_context()
    return y


def nano_prefill_packed(ours, x_packed, cu, slots, has_initial):
    """x_packed: [sum(L_i), hidden]（多序列一次进 forward）。返回 [N, value_dim]。"""
    set_context(True, gdn_slots=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
                gdn_slots_cpu=slots, gdn_has_initial=has_initial, gdn_cu_seqlens=cu)
    with torch.no_grad():
        y = ours(x_packed)
    reset_context()
    return y


def hf_forward(hf, x_btd, past):
    with torch.no_grad():
        return hf(x_btd, cache_params=past)      # [B, T, value_dim]


def close(a, b, tag, atol, rtol):
    d = (a.float() - b.float()).abs().max().item()
    torch.testing.assert_close(a.float(), b.float(), atol=atol, rtol=rtol)
    print(f"  [ok] {tag} (max|Δ|={d:.3e})")


def test_a_single_seq(cfg, no_bf16):
    for dtype, (atol, rtol) in [(torch.float32, (2e-5, 2e-5)), (torch.bfloat16, (6e-2, 6e-2))]:
        if dtype is torch.bfloat16 and no_bf16:
            continue
        print(f"[A] {str(dtype).split('.')[-1]}: prefill(130) + decode(8) vs HF")
        torch.manual_seed(0)
        hf, ours = build_pair(cfg, dtype)
        past = new_cache(cfg)
        L, S = 130, 8
        x = (torch.randn(1, L + S, cfg.hidden_size) * 0.1).to(dtype)
        y_hf = hf_forward(hf, x[:, :L], past)
        y_ours = nano_prefill(ours, [[x[:, :L]]], [0], [False])
        close(y_hf[0], y_ours, "prefill out", atol, rtol)
        for t in range(S):
            nxt = (torch.randn(1, 1, cfg.hidden_size) * 0.1).to(dtype)
            yh = hf_forward(hf, nxt, past)                    # HF 走 recurrent 单 token 路径
            yo = nano_decode_packed(ours, nxt[0], [0])        # nano decode: [1, value_dim]
            close(yh[0, 0], yo[0], f"decode step {t}", atol, rtol)


def test_b_chunked(cfg):
    print("[B] chunked prefill (100+30) == full prefill (130)（nano 自对拍, fp32）")
    torch.manual_seed(1)
    hf, ours = build_pair(cfg, torch.float32)
    x = torch.randn(1, 130, cfg.hidden_size) * 0.1
    y_full = nano_prefill(ours, [[x]], [1], [False])
    ours.conv_pool.zero_(); ours.ssm_pool.zero_()
    y_chunk = nano_prefill(ours, [[x[:, :100], x[:, 100:]]], [1], [False])
    close(y_full, y_chunk, "chunked == full", 2e-5, 2e-5)


def test_c_two_seqs(cfg):
    print("[C] 双序列 packed prefill(90) + 批量 decode(6) vs HF batch-2（fp32）")
    torch.manual_seed(2)
    hf, ours = build_pair(cfg, torch.float32)
    past = new_cache(cfg)
    L = 90
    x1 = torch.randn(1, L, cfg.hidden_size) * 0.1
    x2 = torch.randn(1, L, cfg.hidden_size) * 0.1
    y_pack = nano_prefill_packed(ours, torch.cat([x1[0], x2[0]]), [0, L, 2 * L], [0, 1], [False, False])
    y_hf = hf_forward(hf, torch.cat([x1, x2], dim=0), past)   # [2, L, value_dim]
    close(y_pack[:L], y_hf[0], "seq0 prefill", 2e-4, 2e-4)
    close(y_pack[L:], y_hf[1], "seq1 prefill", 2e-4, 2e-4)
    for t in range(6):
        n1 = torch.randn(1, 1, cfg.hidden_size) * 0.1
        n2 = torch.randn(1, 1, cfg.hidden_size) * 0.1
        y2 = nano_decode_packed(ours, torch.stack([n1[0, 0], n2[0, 0]]), [0, 1])
        yh = hf_forward(hf, torch.cat([n1, n2], dim=0), past)
        close(y2[0], yh[0, 0], f"batch decode {t} seq0", 2e-4, 2e-4)
        close(y2[1], yh[1, 0], f"batch decode {t} seq1", 2e-4, 2e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()
    cfg = make_tiny_config()
    test_a_single_seq(cfg, args.no_bf16)
    test_b_chunked(cfg)
    test_c_two_seqs(cfg)
    print("\nALL GDN PARITY TESTS PASSED")


if __name__ == "__main__":
    main()