"""LoRA on Inkling 2 Mini that vLLM can serve: targets and adapter renaming, shared by the SFT and GRPO recipes.

From Quentin Gallouédec's Inkling 2 Mini AsyncGRPO Verus run.
"""

import json
import os

from safetensors.torch import load_file, save_file

MODEL = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

# vLLM serves the NVFP4 experts, which take no LoRA: adapt the (bf16) attention projections only
TARGET_MODULES = (
    r".*language_model.*\.self_attn\.(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear|o_proj\.gate_proj"
    r"|sink_proj|relative_position_bias\.linear)"
)
# PEFT saves the adapter under transformers' module names, vLLM's Inkling 2 LoRA reads the checkpoint's
HF_TO_CHECKPOINT = [
    (".model.language_model.", ".model.llm."),
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
]
VLLM_TARGET_MODULES = ["wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv", "wo_ud"]


def to_vllm_adapter(adapter_dir):
    """Rename a saved PEFT adapter in place so that vLLM can load it."""
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    tensors = {}
    for name, tensor in load_file(path).items():
        for old, new in HF_TO_CHECKPOINT:
            name = name.replace(old, new)
        tensors[name] = tensor
    save_file(tensors, path)
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(config_path) as f:
        config = json.load(f)
    config["target_modules"] = VLLM_TARGET_MODULES
    with open(config_path, "w") as f:
        json.dump(config, f)
