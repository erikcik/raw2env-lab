"""Architecture helpers for the released Raw2Env LoRA adapters."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = json.loads((HERE / "architectures.json").read_text())
MATRIX = HERE.parent / "study" / "run_matrix.json"
TARGETS = (r"model\.language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|"
           r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(?:gate|up|down)_proj)")


def modules(cfg):
    """Yield (module path, in_features, out_features) for every adapted text layer."""
    h, m = cfg["hidden_size"], cfg["intermediate_size"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    key = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    val = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    heads = cfg["linear_num_value_heads"]
    mixers = {
        "full_attention": ("self_attn", {"q_proj": (h, 2 * q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h)}),
        "linear_attention": ("linear_attn", {"in_proj_qkv": (h, 2 * key + val), "in_proj_z": (h, val),
                                             "in_proj_a": (h, heads), "in_proj_b": (h, heads), "out_proj": (val, h)}),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        name, parts = mixers[kind]
        for block, sizes in ((name, parts), ("mlp", {"gate_proj": (h, m), "up_proj": (h, m), "down_proj": (m, h)})):
            for leaf, (n_in, n_out) in sizes.items():
                yield f"model.language_model.layers.{i}.{block}.{leaf}", n_in, n_out


def expected(arch):
    r = arch["r"]
    out = {}
    for path, n_in, n_out in modules(arch["text_config"]):
        out[f"base_model.model.{path}.lora_A.weight"] = (r, n_in)
        out[f"base_model.model.{path}.lora_B.weight"] = (n_out, r)
    return out


def slots():
    return {s["slot"]: s for s in json.loads(MATRIX.read_text())["slots"] if s["trained"]}


def adapter_config(arch):
    """The exact PEFT 0.22 config shape saved by training/train.py for these architectures."""
    return {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "astra_config": None,
        "auto_mapping": None,
        "base_model_name_or_path": arch["base_model"],
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "kasa_config": None,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": arch["lora_alpha"],
        "lora_bias": False,
        "lora_dropout": 0.0,
        "lora_ga_config": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "monteclora_config": None,
        "peft_type": "LORA",
        "peft_version": "0.22.0",
        "qalora_group_size": 16,
        "r": arch["r"],
        "rank_pattern": {},
        "revision": arch["revision"],
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                           "in_proj_a", "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"],
        "target_parameters": None,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        "velora_config": None,
    }
