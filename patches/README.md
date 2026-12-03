# LeRobot patches

RealMirror pins LeRobot at `fe88c5942`. Two patches live here; **pick one** —
they are mutually exclusive because both rewrite the same policy configs.

| Patch | Basis | Use when |
|---|---|---|
| `lerobot_customizations.patch` | `fe88c5942` | Benchmark / training default: platform adaptation for ACT, Diffusion, pi0 and SmolVLA (chunk 30, local SmolVLM2 weights, temporal ensembling on) |
| `lerobot_supertiny_full.patch` | `fe88c5942` | A2 real-robot profile: everything above, **plus** the `supertiny` / `supertinylang` policies, 36-dim state/action padding and temporal ensembling disabled |

## One command

From the repository root:

```bash
bash patches/apply_lerobot_patch.sh                  # benchmark / training profile
bash patches/apply_lerobot_patch.sh --profile full   # A2 real-robot profile
```

The script checks out the pinned commit, refuses to run on a dirty tree, applies the
selected patch and verifies the result (policy registration for `full`, temporal-ensembling
marker for `customizations`).

## Manual equivalent

```bash
cd thirdparty/lerobot
git checkout fe88c5942cce222c5463350d999a463b9016cf8c

# one of the two:
git apply ../../patches/lerobot_customizations.patch
# or
git apply ../../patches/lerobot_supertiny_full.patch
```

`lerobot_supertiny_full.patch` is a complete diff against `fe88c5942`: applying it alone
reproduces the validated A2 tree byte for byte. Applying both patches fails by design.

## What the full patch adds on top of the customization set

- `common/policies/supertiny/` — ResNet18 + MLP state encoder + 4-layer Transformer decoder, chunk 30, dim 128
- `common/policies/supertinylang/` — same, plus a frozen `t5-small` language encoder projected to 128 dims
- registration in `common/policies/factory.py` and `common/policies/__init__.py`
- `max_state_dim` / `max_action_dim` 32 → 36 in the SmolVLA config
- `temporal_ensemble_coeff` 0.01 → `None` in ACT, Diffusion and SmolVLA (open-loop chunk execution)

## Verify

```bash
cd thirdparty/lerobot
python -c "from lerobot.common.policies.factory import get_policy_class; \
print(get_policy_class('supertiny').__name__, get_policy_class('supertinylang').__name__)"
```

Expected: `SuperTinyPolicy SuperTinyLangPolicy`.

## Cautions

- Ensembling off changes inference behaviour; numbers produced with this tree are not
  comparable with the ensembling-on default.
- 32 → 36 dims makes 32-dim SmolVLA checkpoints incompatible; train from scratch.
