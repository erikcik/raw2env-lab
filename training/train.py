"""LoRA supervised training for one slot of study/run_matrix.json: the tuned builder or a student.

    # builder (arm C)
    python3 training/train.py --slot builder-tuned-s1 --data /data/builder.manifest.json \
        --model-dir /models/Qwen3.8-27B --protocol protocol/PROTOCOL.md --out /runs/builder-tuned-s1
    # student: the data is the matched file that budget.py wrote
    python3 training/train.py --slot premise-bird-D-s1 --budget /runs/budget/premise-bird/budget.json \
        --model-dir /models/Qwen3.5-9B --protocol protocol/PROTOCOL.md --evidence /runs/evidence --out /runs/premise-bird-D-s1

Model, revision, rank, alpha, arm and seed come from the run matrix. Nothing is downloaded. Add --check-data to
tokenise and stop. Exit code 75 means interrupted and saved: run the same command again.
"""
import argparse
import datetime
import json
import math
import os
import random
import shutil
import signal
import subprocess
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import common as C

RECIPE = {  # protocol sections 5 and 6
    "student": dict(epochs=2, step_tokens=4096, accumulate=0, lr=1e-4, warmup=0.03, clip=1.0),
    "builder": dict(epochs=3, step_tokens=0, accumulate=4, lr=1e-4, warmup=0.03, clip=1.0),
}
EXIT_INTERRUPTED = 75
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
                "out_proj", "gate_proj", "up_proj", "down_proj")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def plan_steps(lengths, seed, recipe):
    """Optimizer steps as lists of example indices. Students: whole examples until >= step_tokens assistant tokens;
    a tail under half a step joins the previous step. Builder: `accumulate` examples per step."""
    steps = []
    for epoch in range(recipe["epochs"]):
        order = list(range(len(lengths)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        first, cur, tokens = len(steps), [], 0
        for i in order:
            cur.append(i)
            tokens += lengths[i]
            full = tokens >= recipe["step_tokens"] if recipe["step_tokens"] else len(cur) == recipe["accumulate"]
            if full:
                steps.append(cur)
                cur, tokens = [], 0
        if cur:
            if recipe["step_tokens"] and len(steps) > first and tokens < recipe["step_tokens"] / 2:
                steps[-1] += cur
            else:
                steps.append(cur)
    return steps


def resolve_data(args, slot, selftest_ok):
    """-> (jsonl path, provenance, max_len). Students only train on a file that matches its budget.json."""
    if C.role_of(slot) == "builder":
        C.need(args.data and not args.budget, "the builder takes --data <manifest>")
        man, data = C.load_manifest(args.data, selftest_ok)
        C.need(man["slot_group"] == slot["slot"] and man["arm"] == slot["arm"],
               f"manifest must have slot_group {slot['slot']} and arm {slot['arm']}")
        return data, {"evidence_status": man["evidence_status"], "manifests": [man]}, args.max_len or C.BUILDER_MAX_LEN
    C.need(args.budget and not args.data, "students take --budget <budget.json> from budget.py")
    b = json.loads(Path(args.budget).read_text())
    C.need(b["group"] == slot["token_budget_group"], f"budget is for {b['group']}, slot needs {slot['token_budget_group']}")
    C.need(b["evidence_status"] == C.MEASURED or (selftest_ok and b["evidence_status"] == C.SELFTEST),
           f"budget evidence_status {b['evidence_status']!r} is not {C.MEASURED}")
    C.need(args.max_len in (None, b["max_len"]), "--max-len differs from the budget's")
    arm = b["arms"][slot["arm"]]
    data = Path(args.budget).resolve().parent / arm["matched_file"]
    C.need(C.sha_file(data) == arm["matched_sha256"], f"{data}: changed since budget.py wrote it")
    return data, {"evidence_status": b["evidence_status"], "t_star": b["t_star"], "assistant_tokens": arm["assistant_tokens"],
                  "manifests": [arm["source_manifest"]]}, b["max_len"]


def load_examples(data, tok, max_len):
    examples = []
    for n, row in enumerate(C.read_rows(data), 1):
        ids, labels = C.encode(tok, row)
        C.need(len(ids) <= max_len or max_len == C.BUILDER_MAX_LEN,
               f"{data}:{n}: longer than {max_len}; rebuild the matched files")
        if len(ids) <= max_len:  # builder rows over length are dropped and counted, never cut
            examples.append((ids, labels))
    C.need(examples, "no example fits the length limit")
    return examples


def apply_lora(model, slot, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    targets = [n for n, m in model.named_modules()
               if n.startswith("model.language_model.layers.")
               and n.split(".")[-1] in LORA_TARGETS and isinstance(m, torch.nn.Linear)]
    C.need(targets, "no LoRA target found in the text model")
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)  # LoRA initialisation
    return get_peft_model(model, LoraConfig(r=slot["lora_r"], lora_alpha=slot["lora_alpha"], lora_dropout=0.0,
                                            bias="none", target_modules=list(LORA_TARGETS),
                                            task_type="CAUSAL_LM")), len(targets)


def step_loss(model, examples, idxs, pad_id, device, micro_tokens):
    """Mean cross-entropy over all assistant tokens of one optimizer step; gradients are accumulated."""
    import torch
    base = model.get_base_model()
    total = sum(C.n_assistant(examples[i][1][1:]) for i in idxs)
    order, batches = sorted(idxs, key=lambda i: -len(examples[i][0])), []
    for i in order:  # longest first, right padded, padded size <= micro_tokens
        if batches and (len(batches[-1]) + 1) * len(examples[batches[-1][0]][0]) <= micro_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    seen = 0.0
    for batch in batches:
        width = len(examples[batch[0]][0])
        x = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
        y = torch.full_like(x, -100)
        mask = torch.zeros_like(x)
        for r, i in enumerate(batch):
            ids, labels = examples[i]
            x[r, :len(ids)] = torch.tensor(ids, device=device)
            y[r, :len(ids)] = torch.tensor(labels, device=device)
            mask[r, :len(ids)] = 1
        hidden = base.model.language_model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        keep = y[:, 1:] != -100
        # Logits only where there is a label: the full [batch, length, vocabulary] tensor does not fit.
        h, target = hidden[:, :-1][keep], y[:, 1:][keep]
        loss = sum(torch.nn.functional.cross_entropy(base.lm_head(h[s:s + 2048]).float(), target[s:s + 2048], reduction="sum")
                   for s in range(0, len(target), 2048)) / total
        loss.backward()
        seen += float(loss.detach())
    return seen


def train(model, examples, slot, out, device, pad_id, meta, recipe, micro_tokens=16384, save_every=20,
          max_steps=None, stop_after=None):
    """`model` is the bare base model. Returns (status, losses)."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = slot["seed"]
    random.seed(seed)
    model.config.use_cache = False
    model, n_targets = apply_lora(model, slot, seed)
    model.to(device)
    model.train()
    if device == "cuda":
        base = model.get_base_model()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    plan = plan_steps([C.n_assistant(l) for _, l in examples], seed, recipe)
    plan = plan[:max_steps] if max_steps else plan
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe["lr"], betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, round(recipe["warmup"] * len(plan)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, len(plan) - warm))))
    meta = {**meta, "total_steps": len(plan), "lora_modules": n_targets}

    step, losses, ckpt = 0, [], out / "_resume"
    if (ckpt / "state.pt").exists():
        state = torch.load(ckpt / "state.pt", map_location=device, weights_only=True)
        C.need(state["meta"] == json.dumps(meta, sort_keys=True), f"{ckpt} belongs to a different run; use a new --out")
        set_peft_model_state_dict(model, load_file(str(ckpt / "adapter.safetensors")))
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step, losses = state["step"], state["losses"]

    def save():
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        tmp = out / "_resume.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        save_file({k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()},
                  str(tmp / "adapter.safetensors"))
        torch.save({"step": step, "losses": losses, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "meta": json.dumps(meta, sort_keys=True)}, tmp / "state.pt")
        for p in tmp.iterdir():  # a preempted machine keeps only what reached the disk
            with open(p, "rb") as f:
                os.fsync(f.fileno())
        shutil.rmtree(ckpt, ignore_errors=True)
        os.replace(tmp, ckpt)

    flag = []
    old = signal.signal(signal.SIGTERM, lambda *_: flag.append(1))
    try:
        while step < len(plan):
            opt.zero_grad(set_to_none=True)
            loss = step_loss(model, examples, plan[step], pad_id, device, micro_tokens)
            C.need(math.isfinite(loss), f"loss is {loss} at step {step + 1}")
            torch.nn.utils.clip_grad_norm_(params, recipe["clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(loss)
            print(f"step {step}/{len(plan)} loss {loss:.4f}", flush=True)
            if step < len(plan) and (flag or step == stop_after):
                save()
                return "interrupted", losses
            if save_every and step < len(plan) and step % save_every == 0:
                save()
    finally:
        signal.signal(signal.SIGTERM, old)

    name = model.peft_config["default"]
    pin = C.PINS[C.role_of(slot)]
    name.base_model_name_or_path, name.revision = pin["repo"], pin["revision"]  # not the local folder path
    model.save_pretrained(str(out), save_embedding_layers=False)
    (out / "train_log.jsonl").write_text("".join(json.dumps({"step": i + 1, "loss": v}) + "\n" for i, v in enumerate(losses)))
    shutil.rmtree(ckpt, ignore_errors=True)
    return "done", losses


def write_record(out, slot, prov, data, examples, started, protocol, code_commit, extra):
    """train_record.json is study/intake.py's run record without "sets", which the evaluator adds. intake accepts no other
    keys, so everything else goes to train_details.json."""
    out = Path(out)
    rec = {"evidence_status": prov["evidence_status"], "slot": slot["slot"], "run_id": f"{slot['slot']}-{started}",
           "base_model": slot["base_model"], "base_revision": slot["base_revision"], "seed": slot["seed"],
           "started_at": started, "finished_at": now(), "code_commit": code_commit, "protocol_sha256": C.sha_file(protocol),
           "adapter_file": "adapter_model.safetensors", "adapter_sha256": C.sha_file(out / "adapter_model.safetensors"),
           "training_log_sha256": C.sha_file(out / "train_log.jsonl"), "training_data_sha256": C.sha_file(data),
           "trained_assistant_tokens": sum(C.n_assistant(l) for _, l in examples)}
    details = {"evidence_status": prov["evidence_status"], "slot": slot["slot"], "examples": len(examples),
               "lora_r": slot["lora_r"], "lora_alpha": slot["lora_alpha"], "data_manifests": prov["manifests"],
               "t_star": prov.get("t_star"), **extra}
    (out / "train_details.json").write_text(json.dumps(details, indent=1) + "\n")
    (out / "train_record.json").write_text(json.dumps(rec, indent=1) + "\n")  # written last: marks the run finished
    return rec


def commit():
    """The commit, only when training/ is committed and unchanged; a real run needs that."""
    def git(*a):
        return subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True)
    head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "training", "study")
    C.need(head.returncode == 0 and not dirty.stdout.strip(), "commit training/ and study/ before a real run")
    return head.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slot", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", required=True, help="the frozen protocol file this run follows")
    ap.add_argument("--data", help="builder only: data manifest")
    ap.add_argument("--budget", help="students only: budget.json")
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--micro-tokens", type=int, default=16384, help="padded tokens per forward pass (memory, not recipe)")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--evidence", type=Path, help="premise training: frozen items and verified task manifest")
    a = ap.parse_args()

    slot = C.load_slot(a.slot)
    role = C.role_of(slot)
    pin = C.PINS[role]
    C.need((slot["base_model"], slot["base_revision"]) == (pin["repo"], pin["revision"]), "run matrix and pins.json disagree")
    C.need(not C.inside(a.out, C.ROOT), "--out must be outside the lab repository")
    C.need(Path(a.protocol).is_file(), f"no protocol file at {a.protocol}")
    out = Path(a.out)
    C.need(not (out / "train_record.json").exists(), f"{out} already holds a finished run")
    data, prov, max_len = resolve_data(a, slot, selftest_ok=False)
    if slot["study"] == "premise" and not a.check_data:
        import sys
        sys.path.insert(0, str(C.ROOT / "auxiliary"))
        import metrics
        C.need(a.evidence, "premise training requires --evidence and at least 600 verified tasks")
        try:
            frozen, _ = metrics.intake.load_freeze(a.evidence)
            C.need(frozen["protocol_sha256"] == C.sha_file(a.protocol), "different protocol from the evidence freeze")
            metrics.require_premise(a.evidence)
        except metrics.Rejected as exc:
            raise C.Refused(str(exc)) from exc
    code = None if a.check_data else commit()
    C.verify_model_dir(a.model_dir, role)
    tok = C.load_tokenizer(a.model_dir)
    examples = load_examples(data, tok, max_len)
    print(f"{len(examples)} examples, {sum(C.n_assistant(l) for _, l in examples)} assistant tokens")
    if a.check_data:
        return 0

    import torch
    from transformers import AutoModelForImageTextToText
    C.need(torch.cuda.is_available(), "real runs need a CUDA GPU (selftest.py is the CPU path)")
    started_file = out / "started_at"
    out.mkdir(parents=True, exist_ok=True)
    if not started_file.exists():
        started_file.write_text(now())
    started = started_file.read_text().strip()
    model = AutoModelForImageTextToText.from_pretrained(a.model_dir, dtype=torch.bfloat16, local_files_only=True,
                                                        trust_remote_code=False)
    meta = {"slot": slot["slot"], "data_sha256": C.sha_file(data), "code_commit": code,
            "protocol_sha256": C.sha_file(a.protocol), "recipe": RECIPE[role], "max_len": max_len}
    status, _ = train(model, examples, slot, out, "cuda", tok.pad_token_id, meta, RECIPE[role], a.micro_tokens, a.save_every)
    if status != "done":
        return EXIT_INTERRUPTED
    import peft
    import transformers
    write_record(out, slot, prov, data, examples, started, a.protocol, code,
                 {"recipe": RECIPE[role], "max_len": max_len, "gpu": torch.cuda.get_device_name(0),
                  "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}})
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
