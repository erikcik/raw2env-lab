"""PEFT compatibility of a released Raw2Env adapter. Needs numpy and safetensors; torch/transformers/peft for full loads.

  python3 hf/check_peft.py structure DIR    check config, tensor names, shapes and non-zero factors
  python3 hf/check_peft.py full DIR         load onto the full-size architecture without base weights
  python3 hf/check_peft.py forward          tiny random base: outputs change, unload restores, merge agrees
"""
import copy
import json
import sys
import tempfile
import warnings
from pathlib import Path

import ml_dtypes  # noqa: F401  (registers bfloat16 for numpy)
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

import adapters


def config(arch):
    from transformers import Qwen3_5Config
    text = dict(arch["text_config"], vocab_size=arch.get("vocab_size", 248320), full_attention_interval=4,
                rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                 "mrope_interleaved": True, "mrope_section": [11, 11, 10]})
    vision = {"depth": 1, "hidden_size": 64, "intermediate_size": 64, "num_heads": 4,
              "out_hidden_size": text["hidden_size"], "num_position_embeddings": 16}
    return Qwen3_5Config(text_config=text, vision_config=vision)


def role_of(directory):
    cfg = json.loads((Path(directory) / "adapter_config.json").read_text())
    for role, arch in adapters.ARCH.items():
        if cfg.get("base_model_name_or_path") == arch["base_model"]:
            return role, cfg
    raise SystemExit("base_model_name_or_path does not match either released architecture")


def structure(directory, arch=None):
    directory = Path(directory)
    cfg = json.loads((directory / "adapter_config.json").read_text())
    if arch is None:
        role, cfg = role_of(directory)
        arch = adapters.ARCH[role]
    else:
        role = "student"
    assert cfg.get("r") == arch["r"] and cfg.get("lora_alpha") == arch["lora_alpha"], "rank or alpha differs"
    want = adapters.expected(arch)
    path = directory / "adapter_model.safetensors"
    with safe_open(path, framework="np") as f:
        got = {k: f.get_tensor(k).shape for k in f.keys()}
        meta = f.metadata() or {}
        assert set(got) == set(want), "tensor names differ"
        assert all(got[k] == want[k] for k in want), "tensor shapes differ"
        assert all(np.isfinite(f.get_tensor(k)).all() and np.any(f.get_tensor(k)) for k in want), "zero tensor"
        assert "format" in meta
    return role, len(want)


def full(directory):
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    role, _ = structure(directory)
    arch = adapters.ARCH[role]
    with torch.device("meta"):
        base = Qwen3_5ForConditionalGeneration(config(arch))
    linear = {n: (m.in_features, m.out_features) for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)}
    for path, n_in, n_out in adapters.modules(arch["text_config"]):
        assert linear[path] == (n_in, n_out), (path, linear[path], n_in, n_out)
    for module in base.modules():
        for name, p in list(module.named_parameters(recurse=False)):
            setattr(module, name, torch.nn.Parameter(torch.zeros((), dtype=torch.float16).expand(p.shape), requires_grad=False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = PeftModel.from_pretrained(base, str(directory))
    got = [k for k in model.state_dict() if "lora_" in k]
    assert len(got) == 2 * (len(adapters.expected(arch)) // 2), "incomplete module coverage"
    print(f"{role}: PEFT loaded all {len(got)} tensors onto {arch['base_model']} shapes")


def forward():
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    arch = copy.deepcopy(adapters.ARCH["student"])
    arch.update(r=4, lora_alpha=8, vocab_size=128)
    arch["text_config"].update(hidden_size=64, intermediate_size=128, head_dim=64, num_attention_heads=2,
                               num_key_value_heads=1, linear_key_head_dim=16, linear_value_head_dim=16,
                               linear_num_key_heads=4, linear_num_value_heads=4, num_hidden_layers=4,
                               layer_types=["linear_attention"] * 3 + ["full_attention"])
    torch.manual_seed(0)
    base = Qwen3_5ForConditionalGeneration(config(arch)).float().eval()
    ids = torch.arange(1, 13)[None]
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        d = Path(d)
        rng = np.random.default_rng(0)
        tensors = {k: (rng.normal(0, 0.02, size=s)).astype(np.float16) for k, s in adapters.expected(arch).items()}
        save_file(tensors, d / "adapter_model.safetensors", metadata={"format": "pt"})
        (d / "adapter_config.json").write_text(json.dumps(adapters.adapter_config(arch), indent=2))
        structure(d, arch)
        before = base(input_ids=ids).logits.clone()
        model = PeftModel.from_pretrained(base, str(d))
        on = model(input_ids=ids).logits.clone()
        with model.disable_adapter():
            off = model(input_ids=ids).logits.clone()
        merged = model.merge_and_unload()(input_ids=ids).logits
    assert torch.isfinite(on).all() and torch.equal(before, off)
    change = (on - before).abs().max().item()
    gap = (merged - on).abs().max().item()
    assert change > 1e-6 and gap < change / 10, (change, gap)
    print(f"tiny forward: finite; max logit change {change:.2e}; merge gap {gap:.1e}; disabling restores the base")


if __name__ == "__main__":
    if sys.argv[1:2] == ["structure"] and len(sys.argv) == 3:
        print(structure(sys.argv[2]))
    elif sys.argv[1:2] == ["full"] and len(sys.argv) == 3:
        full(sys.argv[2])
    elif sys.argv[1:] == ["forward"]:
        forward()
    else:
        raise SystemExit(__doc__)
