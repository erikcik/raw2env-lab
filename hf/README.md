# Adapter cards and compatibility checks

This folder contains the model cards for the two released adapter repositories:

| File | Purpose |
|---|---|
| `architectures.json` | Shape fields from the two base configs at their pinned revisions |
| `adapters.py` | Shared module-shape helpers |
| `check_peft.py` | Structure and PEFT loading checks |
| `make_cards.py` | Writes `builder.md` and `student.md` from `results/results.json` and `registry/slots.json` |
| `test_adapters.py` | Fast tests |

```bash
python3 hf/make_cards.py                         # refresh cards
python3 hf/make_cards.py --check                 # verify committed cards
python3 hf/check_peft.py structure <slot_dir>    # config, shapes and non-zero factors
python3 hf/check_peft.py full <slot_dir>         # optional: PEFT load on full-size shapes
python3 -m unittest discover -s hf
```

The released weights, slot paths, revisions and digests are in [`../registry/slots.json`](../registry/slots.json).
Every slot has its own checkpoint; the root adapter is a copy of the builder slot or `main-bird-C-s1` for the student.
