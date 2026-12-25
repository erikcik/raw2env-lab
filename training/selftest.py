"""CPU self-test, no network: tiny RANDOM Qwen3.5 models, a tiny tokenizer and programmed rows.

    python3 training/selftest.py

It checks the code path only. Every file it writes is labelled SELFTEST, lives in a temporary folder that is
deleted at the end, and says nothing about model quality.
"""
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import common as C
import train as T
sys.path.insert(0, str(C.ROOT / "study"))
import intake
from budget import build_budget

# Small stand-in for the Qwen3.5 template: same thinking-off generation prompt and end token, tool calls included.
TEMPLATE = (
    "{%- for m in messages %}{%- if m.role == 'assistant' %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{{- m.content or '' }}{%- for c in m.tool_calls or [] %}{{- '<call>' + c.function.name }}"
    "{%- for k, v in c.function.arguments.items() %}{{- ' ' + k + '=' + v|string }}{%- endfor %}{{- '</call>' }}"
    "{%- endfor %}{{- '<|im_end|>\\n' }}{%- else %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}"
    "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}")


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator([TEMPLATE], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token=C.END, pad_token="<|endoftext|>", chat_template=TEMPLATE)


def tiny_model(vocab):
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    torch.manual_seed(0)
    text = dict(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                linear_conv_kernel_dim=4, max_position_embeddings=2048, mtp_num_hidden_layers=0,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25,
                                     mrope_section=[2, 1, 1], mrope_interleaved=True))
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16, deepstack_visual_indexes=[])
    return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False))


def write_data(folder, group, arm, n):
    rows = [{"messages": [{"role": "user", "content": f"{arm} test question {i}"},
                          {"role": "assistant", "content": "", "tool_calls": [
                              {"function": {"name": "run", "arguments": json.dumps({"q": i})}}]},
                          {"role": "tool", "content": "7"},
                          {"role": "assistant", "content": f"answer {i}"}]} for i in range(n)]
    data = folder / f"{group}-{arm}.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    man = folder / f"{group}-{arm}.manifest.json"
    man.write_text(json.dumps({"evidence_status": C.SELFTEST, "data_file": data.name, "data_sha256": C.sha_file(data),
                               "source": "programmed rows from selftest.py", "source_revision": "none-needed",
                               "license": "CC0-1.0", "training_permitted": True, "slot_group": group, "arm": arm}))
    return man, rows


def refused(fn):
    try:
        fn()
    except C.Refused:
        return True
    return False


def main():
    import torch
    from safetensors.torch import load_file
    tok = tiny_tokenizer()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # labels cover exactly the two assistant turns, tool call included
        man, rows = write_data(tmp, "premise-bird", "D", 6)
        ids, labels = C.encode(tok, rows[0])
        got = tok.decode([v for v in labels if v != -100])
        assert got == f"<call>run q=0</call>{C.END}answer 0{C.END}", got
        assert refused(lambda: C.load_manifest(man)), "test data must be refused by a real run"
        assert refused(lambda: C.encode(tok, {"messages": [{"role": "assistant", "content": "<think>x</think>"}]}))

        manifests = {"D": man, **{a: write_data(tmp, "premise-bird", a, n)[0] for a, n in [("E", 9), ("F", 8), ("H", 2)]}}
        assert refused(lambda: build_budget("premise-bird", {"D": man}, tok, tmp / "x", selftest_ok=True))
        b = build_budget("premise-bird", manifests, tok, tmp / "budget", selftest_ok=True)
        tokens = {a: v["assistant_tokens"] for a, v in b["arms"].items()}
        assert b["t_star"] == min(b["arms"][a]["available_tokens"] for a in "DEF"), b
        assert all(tokens[a] <= b["t_star"] for a in "DEF") and b["arms"]["H"]["below_target"], tokens
        assert refused(lambda: T.resolve_data(Namespace(data=None, budget=tmp / "budget/budget.json", max_len=None),
                                              C.load_slot("premise-bird-E-s1"), selftest_ok=False))

        for slot_id, group in [("premise-bird-E-s1", "premise-bird"), ("builder-tuned-s1", "builder-tuned-s1")]:
            slot = C.load_slot(slot_id)
            role = C.role_of(slot)
            if role == "builder":
                args = Namespace(data=write_data(tmp, group, "C", 9)[0], budget=None, max_len=None)
            else:
                args = Namespace(data=None, budget=tmp / "budget/budget.json", max_len=None)
            data, prov, max_len = T.resolve_data(args, slot, selftest_ok=True)
            examples = T.load_examples(data, tok, max_len)
            recipe = {**T.RECIPE[role], "lr": 1e-2}
            if recipe["step_tokens"]:
                recipe["step_tokens"] = 40
            meta = {"slot": slot_id, "evidence_status": C.SELFTEST}
            run = lambda out, **kw: T.train(tiny_model(len(tok)), examples, slot, tmp / out, "cpu", tok.pad_token_id, meta,
                                            recipe, micro_tokens=400, save_every=0, **kw)
            status, full = run(f"{role}-a")
            assert status == "done" and len(full) >= 3, (status, full)
            assert run(f"{role}-b", stop_after=2)[0] == "interrupted"
            status, resumed = run(f"{role}-b")
            assert status == "done" and max(abs(x - y) for x, y in zip(full, resumed)) < 1e-5, (full, resumed)
            a, b2 = (load_file(str(tmp / f"{role}-{x}" / "adapter_model.safetensors")) for x in "ab")
            assert all(torch.allclose(a[k], b2[k], atol=1e-6) for k in a)
            assert any(a[k].abs().sum() > 0 for k in a if "lora_B" in k), "adapter did not move"
            assert all("language_model" in k for k in a) and any("linear_attn" in k for k in a)
            cfg = json.loads((tmp / f"{role}-a" / "adapter_config.json").read_text())
            assert (cfg["r"], cfg["lora_alpha"], cfg["revision"]) == (slot["lora_r"], slot["lora_alpha"], C.PINS[role]["revision"])
            rec = T.write_record(tmp / f"{role}-a", slot, prov, data, examples, T.now(), C.__file__, "selftest", {})
            assert rec["evidence_status"] == C.SELFTEST
            assert set(rec) | {"sets"} == intake.RUN_KEYS, set(rec) ^ intake.RUN_KEYS
            print(f"{role}: {len(full)} steps, interrupt and resume match")
    print("SELFTEST OK (SELFTEST code check, not a result)")


if __name__ == "__main__":
    main()
