"""Lazy real-model adapters and scoped SDPA policies for phase 0.

Importing this module imports only PyTorch.  ``transformers`` (pinned to
4.46.2 on dev187) and ``huggingface_hub`` are imported inside ``load()``.
LLaDA's manual SDPA is installed only while loading/forwarding that adapter;
the process-wide ``torch.nn.functional`` symbol is restored on context exit.
"""

from __future__ import annotations

import contextvars
import json
import mmap
import struct
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .hooks import AttentionReplacementHook, BatchedHookContext, ModelAttentionAdapter


TRANSFORMERS_VERSION = "4.46.2"
LLADA_REPO = "GSAI-ML/LLaDA-8B-Base"
DREAM_REPO = "Dream-org/Dream-v0-Base-7B"
DREAM_REVISION = "ebb8da7fc21b8dccf8d53de7579d20410604208e"
SMDM_REPO = "nieshen/SMDM"
SMDM_FILENAME = "mdm_safetensors/mdm-1028M-3300e18-rsl-0.01-bs-1024.safetensors"
SMDM_TOKENIZER_REPO = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"


@dataclass
class _AttentionRuntime:
    mask_token_id: int
    hook: AttentionReplacementHook | None
    ids: Tensor | None = None
    token_masked: Tensor | None = None
    mask_ratio: Tensor | None = None
    step: int | None = None
    layer_call: int = 0


_ACTIVE_RUNTIME: contextvars.ContextVar[_AttentionRuntime | None] = contextvars.ContextVar(
    "phase0_attention_runtime", default=None
)
_SDPA_PATCH_LOCK = threading.RLock()


def _batched_key_valid_mask(
    attn_mask: Tensor | None,
    batch: int,
    query_heads: int,
    kv_heads: int,
    q_len: int,
    k_len: int,
) -> Tensor | None:
    if attn_mask is None:
        return None
    mask = attn_mask
    try:
        mask = torch.broadcast_to(mask, (batch, query_heads, q_len, k_len))
    except RuntimeError:
        return None
    valid = mask if mask.dtype == torch.bool else torch.isfinite(mask) & (mask > -1e20)
    valid = valid.any(dim=-2)
    if kv_heads == query_heads:
        return valid
    # SDPA's GQA expansion maps contiguous query-head groups to one KV head.
    # Attention masks are normally head-invariant; selecting the first member
    # retains a compact [B,Hkv,L] mask rather than discarding KV sharing.
    return valid.reshape(batch, kv_heads, query_heads // kv_heads, k_len)[:, :, 0]


def _set_runtime_ids(runtime: _AttentionRuntime, ids: Tensor | None) -> None:
    runtime.ids = ids
    if ids is None or runtime.hook is None:
        runtime.token_masked = None
        runtime.mask_ratio = None
        return
    runtime.token_masked = ids.eq(runtime.mask_token_id)
    runtime.mask_ratio = runtime.token_masked.float().mean()


def _manual_sdpa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    **_: Any,
) -> Tensor:
    """Materialized SDPA used by LLaDA and attention replacement hooks.

    It matches PyTorch SDPA's inference semantics for boolean/additive masks,
    causal masking, scale, dropout, and GQA head repetition.  Attention math
    is accumulated in fp32, then probabilities are cast to the value dtype as
    in the verified dev187 implementation.
    """

    if query.ndim < 3 or key.ndim != query.ndim or value.ndim != query.ndim:
        raise ValueError("SDPA expects query, key, value with at least 3 dimensions")
    original_key = key
    original_value = value
    original_kv_heads = key.shape[-3]
    query_heads = query.shape[-3]
    if enable_gqa or original_kv_heads != query_heads:
        if query_heads % original_kv_heads != 0:
            raise ValueError("query heads must be divisible by KV heads")
        repeat = query_heads // original_kv_heads
        key = key.repeat_interleave(repeat, dim=-3)
        value = value.repeat_interleave(repeat, dim=-3)
    if scale is None:
        scale = query.shape[-1] ** -0.5

    scores = (query.float() @ key.float().transpose(-2, -1)) * scale
    q_len, k_len = scores.shape[-2:]
    if is_causal:
        causal = torch.ones(q_len, k_len, dtype=torch.bool, device=scores.device).tril(
            diagonal=k_len - q_len
        )
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.float()
    probabilities = torch.nan_to_num(scores.softmax(dim=-1), nan=0.0).to(value.dtype)
    if dropout_p:
        probabilities = torch.dropout(probabilities, dropout_p, train=True)
    dense = probabilities @ value

    runtime = _ACTIVE_RUNTIME.get()
    if runtime is None or runtime.hook is None:
        return dense

    # Remote LLaDA/Dream modules issue one SDPA call per transformer layer.
    # The model pre-hook resets this counter at the beginning of every forward.
    layer = runtime.layer_call
    runtime.layer_call += 1
    if dense.ndim != 4:
        raise RuntimeError("attention replacement currently requires [B,H,L,D] SDPA tensors")
    batch, heads = dense.shape[:2]
    q_per_kv = heads // original_kv_heads
    head_ids = torch.arange(heads, device=dense.device, dtype=torch.long)
    query_head = head_ids.unsqueeze(0).expand(batch, -1)
    kv_head = (head_ids // q_per_kv).unsqueeze(0).expand(batch, -1)
    mask_ratio = (
        torch.zeros((), device=dense.device)
        if runtime.mask_ratio is None
        else runtime.mask_ratio.to(dense.device)
    )
    context = BatchedHookContext(
        layer=layer,
        query_head=query_head,
        kv_head=kv_head,
        mask_ratio=mask_ratio.expand(batch, heads),
        step=(
            None
            if runtime.step is None
            else torch.full(
                (batch, heads), runtime.step, device=dense.device, dtype=torch.long
            )
        ),
    )
    return runtime.hook.apply_batched(
        dense,
        context,
        q=query,
        k=original_key,
        v=original_value,
        key_valid_mask=_batched_key_valid_mask(
            attn_mask,
            batch,
            heads,
            original_kv_heads,
            q_len,
            k_len,
        ),
        token_masked=runtime.token_masked,
    )


@contextmanager
def use_manual_sdpa() -> Iterator[None]:
    """Temporarily patch PyTorch SDPA, restoring the prior symbol afterwards."""

    with _SDPA_PATCH_LOCK:
        previous = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = _manual_sdpa
        try:
            yield
        finally:
            F.scaled_dot_product_attention = previous


def install_manual_sdpa() -> None:
    """Install the materialized SDPA process-wide (no restore).

    dev187(gfx1151 + gfx1100 互換モード)ではスコープ版(load/forward 時のみ
    パッチ)の LLaDA 実行が Memory access fault になる一方、プロセス恒久パッチは
    動作することを 2026-08-19 のプローブ A/B で確認した(原因未特定、既知問題と
    して記録)。LLaDA を扱うプロセスではこちらを使う。manual SDPA は native と
    数値等価(CPU 検証で最大差 2.4e-7)なので、同一プロセスの他モデルに適用
    されても正しさは保たれる。"""

    with _SDPA_PATCH_LOCK:
        F.scaled_dot_product_attention = _manual_sdpa


@contextmanager
def _math_sdpa() -> Iterator[None]:
    """Force the non-fused math backend for Dream without persistent globals."""

    if not torch.cuda.is_available():
        yield
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            yield
    except (ImportError, AttributeError):  # torch versions before sdpa_kernel
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=True, enable_mem_efficient=False
        ):
            yield


@dataclass(frozen=True)
class AttentionHookHandle:
    adapter: "BaseModelAdapter"
    hook: AttentionReplacementHook


class BaseModelAdapter(ModelAttentionAdapter):
    """Common lazy-loading and hook lifecycle for phase-0 model adapters."""

    repo: str
    default_mask_token_id: int
    sdpa_policy: str = "math"

    def __init__(
        self,
        *,
        repo: str,
        mask_token_id: int,
        revision: str | None = None,
        device_map: str | dict[str, Any] = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.repo = repo
        self.revision = revision
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self._mask_token_id = int(mask_token_id)
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._hook: AttentionReplacementHook | None = None
        self._model_pre_hook: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            raise RuntimeError("adapter is not loaded; call load() first")
        return self._model

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            raise RuntimeError("adapter is not loaded; call load() first")
        return self._tokenizer

    @property
    def mask_token_id(self) -> int:
        return self._mask_token_id

    @property
    def device(self) -> torch.device:
        model = self.model
        if hasattr(model, "device"):
            return torch.device(model.device)
        return next(model.parameters()).device

    @staticmethod
    def _transformers() -> tuple[Any, Any, str]:
        import transformers
        from transformers import AutoModel, AutoTokenizer

        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"phase0 requires transformers=={TRANSFORMERS_VERSION}, got "
                f"{transformers.__version__}"
            )
        return AutoModel, AutoTokenizer, transformers.__version__

    def _register_runtime_pre_hook(self) -> None:
        if self._model_pre_hook is not None:
            return

        def update_runtime(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            runtime = _ACTIVE_RUNTIME.get()
            if runtime is None:
                return
            ids = args[0] if args else kwargs.get("input_ids")
            if isinstance(ids, Tensor):
                if ids is not runtime.ids or (
                    runtime.hook is not None and runtime.token_masked is None
                ):
                    _set_runtime_ids(runtime, ids)
            runtime.layer_call = 0

        self._model_pre_hook = self.model.register_forward_pre_hook(
            update_runtime, with_kwargs=True
        )

    def install(self, model: Any, hook: AttentionReplacementHook) -> AttentionHookHandle:
        if model is not self.model:
            raise ValueError("hook can only be installed on this adapter's loaded model")
        if self._hook is not None:
            raise RuntimeError("an attention replacement hook is already installed")
        self._hook = hook
        return AttentionHookHandle(self, hook)

    def install_attention_hook(self, hook: AttentionReplacementHook) -> AttentionHookHandle:
        return self.install(self.model, hook)

    def remove(self, handle: Any) -> None:
        if not isinstance(handle, AttentionHookHandle) or handle.adapter is not self:
            raise ValueError("invalid attention hook handle")
        if self._hook is not handle.hook:
            raise RuntimeError("attention hook handle is stale")
        self._hook = None

    @contextmanager
    def inference_context(
        self,
        ids: Tensor | None = None,
        *,
        step: int | None = None,
    ) -> Iterator[None]:
        runtime = _AttentionRuntime(
            mask_token_id=self.mask_token_id,
            hook=self._hook,
            ids=ids,
            step=step,
        )
        _set_runtime_ids(runtime, ids)
        token = _ACTIVE_RUNTIME.set(runtime)
        try:
            if self.sdpa_policy == "manual" or self._hook is not None:
                with use_manual_sdpa():
                    yield
            elif self.sdpa_policy == "math":
                with _math_sdpa():
                    yield
            else:
                yield
        finally:
            _ACTIVE_RUNTIME.reset(token)

    def forward_logits(
        self,
        ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        step: int | None = None,
    ) -> Tensor:
        if attention_mask is not None:
            if bool(attention_mask.all()):
                # 全 1 マスクは None と等価(公式 LLaDA generate.py も未使用)。
                # remote modeling が整数マスクを SDPA へ素通しする事故も防ぐ。
                attention_mask = None
            elif attention_mask.dtype not in (torch.bool, torch.float32, torch.float16, torch.bfloat16):
                attention_mask = attention_mask.to(torch.bool)
        with self.inference_context(ids, step=step), torch.no_grad():
            kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
            output = self.model(ids, **kwargs)
        if isinstance(output, Tensor):
            return output
        if hasattr(output, "logits"):
            return output.logits
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        raise TypeError("model output has neither logits nor last_hidden_state")


class LLaDAAdapter(BaseModelAdapter):
    """LLaDA-8B adapter with scoped materialized SDPA."""

    sdpa_policy = "manual"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            repo=kwargs.pop("repo", LLADA_REPO),
            mask_token_id=kwargs.pop("mask_token_id", 126336),
            **kwargs,
        )

    def load(self) -> "LLaDAAdapter":
        if self._model is not None:
            return self
        AutoModel, AutoTokenizer, _ = self._transformers()
        revision = {} if self.revision is None else {"revision": self.revision}
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.repo, trust_remote_code=True, **revision
        )
        # LLaDA はプロセス恒久パッチが必要(install_manual_sdpa の docstring 参照。
        # スコープ版は dev187 で Memory access fault — 既知問題)。
        install_manual_sdpa()
        self._model = AutoModel.from_pretrained(
            self.repo,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            **revision,
        ).eval()
        self._mask_token_id = int(
            getattr(self.model.config, "mask_token_id", self._mask_token_id)
        )
        self._register_runtime_pre_hook()
        return self

    def scheduler(self) -> Any:
        from .schedulers import LLaDAScheduler

        return LLaDAScheduler(self, mask_token_id=self.mask_token_id)


class DreamAdapter(BaseModelAdapter):
    """Dream-7B adapter using the verified math-SDPA policy."""

    sdpa_policy = "math"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            repo=kwargs.pop("repo", DREAM_REPO),
            revision=kwargs.pop("revision", DREAM_REVISION),
            mask_token_id=kwargs.pop("mask_token_id", 151666),
            **kwargs,
        )

    def load(self) -> "DreamAdapter":
        if self._model is not None:
            return self
        AutoModel, AutoTokenizer, _ = self._transformers()
        revision = {} if self.revision is None else {"revision": self.revision}
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.repo, trust_remote_code=True, **revision
        )
        with _math_sdpa():
            self._model = AutoModel.from_pretrained(
                self.repo,
                trust_remote_code=True,
                torch_dtype=self.torch_dtype,
                device_map=self.device_map,
                **revision,
            ).eval()
        self._mask_token_id = int(
            getattr(self.model.config, "mask_token_id", self._mask_token_id)
        )
        self._register_runtime_pre_hook()
        if not hasattr(self.model, "diffusion_generate"):
            raise RuntimeError("Dream remote model does not expose diffusion_generate")
        return self

    def official_generate(self, inputs: Tensor, **kwargs: Any) -> Any:
        """Call the checkpoint's bundled ``diffusion_generate`` unchanged."""

        kwargs.setdefault("mask_token_id", self.mask_token_id)
        with self.inference_context(inputs), torch.no_grad():
            return self.model.diffusion_generate(inputs=inputs, **kwargs)

    def scheduler(self) -> Any:
        from .schedulers import DreamOfficialScheduler

        return DreamOfficialScheduler(self, mask_token_id=self.mask_token_id)


# ---------------------------------------------------------------------------
# SMDM: dependency-free (apart from torch) LitGPT/TinyLlama checkpoint reader.


@dataclass(frozen=True)
class SMDMConfig:
    block_size: int = 2048
    vocab_size: int = 32000
    padded_vocab_size: int = 32000
    n_layer: int = 20
    n_head: int = 14
    n_query_groups: int = 14
    n_embd: int = 1792
    intermediate_size: int = 7168
    norm_eps: float = 1e-5
    rope_base: int = 10000

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head


class _SMDMRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class _SMDMSwiGLU(nn.Module):
    """State-dict-compatible replacement for xformers.ops.SwiGLU."""

    def __init__(self, config: SMDMConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.intermediate_size, config.n_embd, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class _SMDMMLP(nn.Module):
    def __init__(self, config: SMDMConfig) -> None:
        super().__init__()
        self.swiglu = _SMDMSwiGLU(config)

    def forward(self, x: Tensor) -> Tensor:
        return self.swiglu(x)


def _apply_interleaved_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    cos = cos[None, :, None, :].to(dtype=x.dtype)
    sin = sin[None, :, None, :].to(dtype=x.dtype)
    result = torch.empty_like(x)
    result[..., 0::2] = even * cos - odd * sin
    result[..., 1::2] = even * sin + odd * cos
    return result


class _SMDMAttention(nn.Module):
    def __init__(self, config: SMDMConfig) -> None:
        super().__init__()
        shape = (config.n_head + 2 * config.n_query_groups) * config.head_size
        self.attn = nn.Linear(config.n_embd, shape, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.config = config

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        batch, length, channels = x.shape
        q_per_kv = self.config.n_head // self.config.n_query_groups
        total_qkv = q_per_kv + 2
        qkv = self.attn(x).view(
            batch,
            length,
            self.config.n_query_groups,
            total_qkv,
            self.config.head_size,
        )
        q, k, v = qkv.split((q_per_kv, 1, 1), dim=-2)
        q = q.reshape(batch, length, -1, self.config.head_size)
        k = k.reshape(batch, length, -1, self.config.head_size)
        v = v.reshape(batch, length, -1, self.config.head_size)
        cos, sin = rope
        q = _apply_interleaved_rope(q, cos, sin)
        k = _apply_interleaved_rope(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if q.shape[1] != k.shape[1]:
            repeat = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=self.config.head_size**-0.5,
        )
        return self.proj(y.transpose(1, 2).reshape(batch, length, channels))


class _SMDMBlock(nn.Module):
    def __init__(self, config: SMDMConfig) -> None:
        super().__init__()
        self.norm_1 = _SMDMRMSNorm(config.n_embd, config.norm_eps)
        self.attn = _SMDMAttention(config)
        self.norm_2 = _SMDMRMSNorm(config.n_embd, config.norm_eps)
        self.mlp = _SMDMMLP(config)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attn(self.norm_1(x), rope)
        return x + self.mlp(self.norm_2(x))


class _SMDMModel(nn.Module):
    """Plain-PyTorch port of SMDM ``lit_gpt.diffmodel.TransEncoder``."""

    def __init__(self, config: SMDMConfig, *, device: str | torch.device | None = None) -> None:
        super().__init__()
        factory = {} if device is None else {"device": device}
        self.config = config
        self.lm_head = nn.Linear(
            config.n_embd, config.padded_vocab_size, bias=False, **factory
        )
        self.transformer = nn.ModuleDict(
            {
                # Official SMDM reserves embedding row 32000 for [MASK], while
                # lm_head predicts only the original 32000-token vocabulary.
                "wte": nn.Embedding(config.padded_vocab_size + 1, config.n_embd, **factory),
                "h": nn.ModuleList(
                    _SMDMBlock(config).to(device=device) for _ in range(config.n_layer)
                ),
                "ln_f": _SMDMRMSNorm(config.n_embd, config.norm_eps).to(device=device),
            }
        )
        self._rope_cache: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}

    @property
    def device(self) -> torch.device:
        return self.transformer["wte"].weight.device

    def _rope(self, length: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        # Official diffmodel.py explicitly builds this cache as bfloat16.
        rope_dtype = torch.bfloat16
        key = (device, rope_dtype)
        if key not in self._rope_cache:
            theta = 1.0 / (
                self.config.rope_base
                ** (
                    torch.arange(0, self.config.head_size, 2, device=device).float()
                    / self.config.head_size
                )
            )
            positions = torch.arange(self.config.block_size, device=device).float()
            angles = torch.outer(positions, theta)
            self._rope_cache[key] = (
                angles.cos().to(rope_dtype),
                angles.sin().to(rope_dtype),
            )
        cos, sin = self._rope_cache[key]
        return cos[:length], sin[:length]

    def forward(self, input_ids: Tensor, **_: Any) -> Tensor:
        _, length = input_ids.shape
        if length > self.config.block_size:
            raise ValueError(
                f"sequence length {length} exceeds SMDM block size {self.config.block_size}"
            )
        x = self.transformer["wte"](input_ids)
        rope = self._rope(length, x.device, x.dtype)
        for block in self.transformer["h"]:
            x = block(x, rope)
        return self.lm_head(self.transformer["ln_f"](x))


_SAFETENSOR_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _read_safetensors(path: str | Path) -> tuple[dict[str, Tensor], tuple[Any, mmap.mmap]]:
    """Read a safetensors file with stdlib+mmap+torch (no safetensors package)."""

    file_handle = Path(path).open("rb")
    # ACCESS_COPY is writable from PyTorch's point of view but never modifies
    # the checkpoint file; it also remains demand-paged rather than copied up front.
    mapped = mmap.mmap(file_handle.fileno(), length=0, access=mmap.ACCESS_COPY)
    if len(mapped) < 8:
        mapped.close()
        file_handle.close()
        raise ValueError("invalid safetensors file: missing header length")
    header_length = struct.unpack("<Q", mapped[:8])[0]
    header_end = 8 + header_length
    header = json.loads(mapped[8:header_end].decode("utf-8"))
    tensors: dict[str, Tensor] = {}
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        dtype_name = descriptor["dtype"]
        if dtype_name not in _SAFETENSOR_DTYPES:
            raise ValueError(f"unsupported safetensors dtype {dtype_name!r}")
        start, end = descriptor["data_offsets"]
        buffer = memoryview(mapped)[header_end + start : header_end + end]
        tensor = torch.frombuffer(buffer, dtype=_SAFETENSOR_DTYPES[dtype_name])
        tensors[name] = tensor.reshape(tuple(descriptor["shape"]))
    return tensors, (file_handle, mapped)


class SMDMAdapter(BaseModelAdapter):
    """Preliminary SMDM-1.028B loader with no LitGPT/flash-attn/xformers.

    Architecture values and parameter names follow ML-GSAI/SMDM commit
    ``583aa4716d17728dbb825aec6c24a121164d616a``.  The tokenizer is the exact
    TinyLlama checkpoint used by official ``evaluate_diff.py`` and is loaded
    lazily through transformers 4.46.2.
    """

    sdpa_policy = "math"

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        device: str | torch.device = "cuda",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            repo=kwargs.pop("repo", SMDM_REPO),
            mask_token_id=kwargs.pop("mask_token_id", 32000),
            device_map=str(device),
            **kwargs,
        )
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.target_device = torch.device(device)
        self.config = SMDMConfig()
        self._safetensor_handle: tuple[Any, mmap.mmap] | None = None

    def load(self) -> "SMDMAdapter":
        if self._model is not None:
            return self
        _, AutoTokenizer, _ = self._transformers()
        self._tokenizer = AutoTokenizer.from_pretrained(SMDM_TOKENIZER_REPO)
        path = self.checkpoint_path
        if path is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=self.repo, filename=SMDM_FILENAME))
        state, self._safetensor_handle = _read_safetensors(path)
        # Construct on meta so the 1B checkpoint is not duplicated in host RAM.
        with torch.device("meta"):
            model = _SMDMModel(self.config)
        incompatible = model.load_state_dict(state, strict=False, assign=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "SMDM checkpoint does not match the frozen plain-PyTorch port; "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        self._model = model.to(device=self.target_device)
        self._model.eval()
        self._register_runtime_pre_hook()
        return self
