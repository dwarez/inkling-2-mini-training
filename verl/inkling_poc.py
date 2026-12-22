"""Inkling Mini's PEFT-to-vLLM adapter bridge for the pinned verl experiment."""

import json
from functools import cache
from pathlib import Path


TARGETS = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.linear": "wo_ud",
    "o_proj.gate_proj": "gate_attn",
    "sink_proj": "attn_sink_proj",
    "relative_position_bias.linear": "wr_du",
}


@cache
def _checkpoint_model_type(path):
    config = Path(path) / "config.json"
    return json.loads(config.read_text()).get("model_type") if config.is_file() else None


def is_inkling(model_config):
    hf_config = getattr(model_config, "hf_config", None)
    model_type = hf_config.model_type if hf_config is not None else _checkpoint_model_type(model_config.path)
    return model_type == "inkling2_loop"


def rollout_adapter_config(config):
    return {**config, "target_modules": list(TARGETS.values())}


def adapter_tensors(params):
    for name, tensor in params:
        head, marker, tail = name.partition(".self_attn.")
        target, separator, lora = tail.rpartition(".lora_")
        if not marker or not separator or target not in TARGETS or lora not in {"A.weight", "B.weight"}:
            raise ValueError(f"Unexpected Inkling adapter tensor: {name}")
        converted = head.replace(".model.language_model", ".model.llm")
        if converted == head:
            raise ValueError(f"Missing Inkling language-model prefix: {name}")
        yield f"{converted}.attn.{TARGETS[target]}.lora_{lora}", tensor


async def receive_adapter(worker, weights, global_steps):
    config = worker.model_config
    peft_config = rollout_adapter_config({"r": config.lora_rank, "lora_alpha": config.lora_alpha, "bias": "none"})
    await worker.server_adapter.update_weights(
        weights, global_steps=global_steps, peft_config=peft_config, base_sync_done=True
    )


def save_adapter(engine, path):
    import torch
    from safetensors.torch import save_file

    params, config = engine.get_per_tensor_param(base_sync_done=True)
    tensors = dict(adapter_tensors(params))
    if torch.distributed.get_rank() == 0:
        path = Path(path) / "lora_adapter"
        path.mkdir(parents=True, exist_ok=True)
        save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, path / "adapter_model.safetensors")
        (path / "adapter_config.json").write_text(json.dumps(rollout_adapter_config(config), default=list) + "\n")
    torch.distributed.barrier()
