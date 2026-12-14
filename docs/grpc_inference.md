# gRPC Remote Inference

This guide runs Isaac Sim rendering and model inference in separate processes. The server loads the LeRobot policy and checkpoint; the Isaac Sim client sends observations and receives action chunks over gRPC.

## 1. Model and LeRobot profile requirements

The two patch profiles are mutually exclusive. Apply the required profile to a clean checkout of the pinned LeRobot submodule before installing it.

| Model type | LeRobot patch profile | Language task required |
|---|---|---|
| `act`, `diffusion`, `smolvla` | `customizations` (default) | SmolVLA only |
| `supertiny` | `full` | No |
| `supertinylang` | `full` | **Yes, non-empty `--task-name`** |

For an A2 benchmark checkpoint, the expected contract is three 256×256 camera images (`head_camera`, `left_wrist_camera`, `right_wrist_camera`), a 26-DOF state vector, and 26-DOF actions. The checkpoint directory must contain its `config.json` and weights, normally `model.safetensors`.

## 2. Install from a clean clone

```bash
git clone https://github.com/terminators2025/RealMirror.git
cd RealMirror
git submodule init && git submodule update

# ACT / Diffusion / SmolVLA:
bash patches/apply_lerobot_patch.sh
# For supertiny / supertinylang, use this instead:
# bash patches/apply_lerobot_patch.sh --profile full

$isaac_sim_dir/python.sh -m pip install -e thirdparty/lerobot
$isaac_sim_dir/python.sh -m pip install -e .
```

`requirements.txt` includes `sentencepiece`, which is required by the T5 tokenizer used by `supertinylang`. The tokenizer and language backbone are loaded through the normal Hugging Face cache on first use.

Update the benchmark asset and checkpoint paths in `tasks/` and `comm_config/configs/` for your machine before running evaluation.

## 3. ACT example

Start the inference server in one shell. The checkpoint exists only on the server; do not pass `--model-path` to a gRPC client.

```bash
$isaac_sim_dir/python.sh script/grpc_server.py \
    --model_type act \
    --model_path /path/to/RealMirror_Benchmark_data/models/Task1_Kitchen_Cleanup/ACT \
    --host 127.0.0.1 \
    --port 50055
```

The server uses the checkpoint's `temporal_ensemble_coeff` when it is set. If the checkpoint leaves it unset, the server uses `--temporal_ensemble_coeff` (default `0.01`). Policy-internal ensembling is disabled so that only the server-side batching engine ensembles actions.

In a second shell, run one headless evaluation rollout:

```bash
$isaac_sim_dir/python.sh script/eval.py \
    --task Task1_Kitchen_Cleanup \
    --model-type act \
    --area-file data/eval/data_area/data_area_task1.txt \
    --arc2gear \
    --num-rollouts 1 \
    --max-horizon 400 \
    --headless \
    --use-grpc \
    --grpc-server 127.0.0.1:50055
```

A successful run logs `Using gRPC remote inference`, saves results under `runs/eval/`, and disconnects from the server during shutdown. Stop the server with `Ctrl+C` after the client exits.

## 4. A2 supertinylang example

Prepare the `full` LeRobot profile as shown above, then start the server with an A2 `supertinylang` checkpoint:

```bash
$isaac_sim_dir/python.sh script/grpc_server.py \
    --model_type supertinylang \
    --model_path /path/to/Task1_Kitchen_Cleanup/supertinylang \
    --host 127.0.0.1 \
    --port 50055
```

Run the evaluation client:

```bash
$isaac_sim_dir/python.sh script/eval.py \
    --task Task1_Kitchen_Cleanup \
    --model-type supertinylang \
    --area-file data/eval/data_area/data_area_task1.txt \
    --arc2gear \
    --num-rollouts 1 \
    --max-horizon 400 \
    --headless \
    --use-grpc \
    --grpc-server 127.0.0.1:50055
```

For interactive inference with `script/infer.py`, provide the task explicitly. The CLI rejects a missing or whitespace-only task before starting Isaac Sim:

```bash
$isaac_sim_dir/python.sh script/infer.py \
    --task Task1_Kitchen_Cleanup \
    --model-type supertinylang \
    --task-name "Pick up the red potato chip and place it into the yellow basket" \
    --arc2gear \
    --headless \
    --use-grpc \
    --grpc-server 127.0.0.1:50055
```

The server also rejects an empty task with gRPC `INVALID_ARGUMENT` before invoking the policy. This is required because `supertinylang` cannot infer without language input.

## 5. Minimal verification checklist

1. `python.sh script/grpc_server.py --help` lists all supported model types.
2. The server logs successful checkpoint loading and `gRPC server started on ...`.
3. The client logs `Using gRPC remote inference` and completes a rollout without loading the checkpoint locally.
4. The server metrics show inference requests and latency, proving that inference ran in the separate process.
5. For `supertinylang`, omitting `--task-name` fails immediately with a clear argument error.

For local use, bind the server to `127.0.0.1`. Only expose the port on a trusted network that you control.
