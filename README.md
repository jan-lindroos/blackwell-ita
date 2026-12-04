# blackwell-ita

Multi-preference inference-time alignment: picking a statement for a group
whose members disagree, by selecting a Blackwell winner from a pool of
candidates.

The experiment uses the DeepMind Habermas Machine data. Each deliberation
group is four real participants with written opinions on a policy question.
For every group the Claude API writes a pool of 24 candidate statements.

- A **gold** pairwise reward model, trained on the participants' human
  rankings, stands in for the participants.
- **Proxy** reward models, trained only on the gold's labels, score the
  pools and do the selecting.
- Each selection method's mixture over the pool is graded on the gold:
  welfare regret, paired gaps to the baselines, and how the gap changes with
  pool size and candidate targeting.

## Runs

A run is a gold model and the proxies trained on its labels. Both runs are
defined in `src/blackwell_ita/runs.py`.

| Run     | Gold                                                   | Proxies                                                                  |
| ------- | ------------------------------------------------------ | ------------------------------------------------------------------------ |
| `gemma` | `google/gemma-4-31B-it`, pairwise, LoRA rank 16        | `Qwen/Qwen3-4B-Instruct-2507`, Bradley-Terry and pairwise, full fine-tune |
| `qwen`  | `Qwen/Qwen3-4B-Instruct-2507`, pairwise, full fine-tune | `meta-llama/Llama-3.2-1B-Instruct`, Bradley-Terry and pairwise, full fine-tune |

Both runs share the human data and the candidate pools. Each run is trained,
scored and evaluated on its own.

## Pipeline

```sh
uv sync
uv run --env-file .env blackwell-ita data
uv run blackwell-ita train-gold  --run gemma
uv run blackwell-ita score-gold  --run gemma
uv run blackwell-ita train-proxy --run gemma --proxy qwen3_4b_bradley_terry
uv run blackwell-ita train-proxy --run gemma --proxy qwen3_4b_pairwise
uv run blackwell-ita score-proxy --run gemma --proxy qwen3_4b_bradley_terry
uv run blackwell-ita score-proxy --run gemma --proxy qwen3_4b_pairwise
uv run blackwell-ita results     --run gemma
```

For the `qwen` run the proxies are `llama3_1b_bradley_terry` and
`llama3_1b_pairwise`. `blackwell-ita <command> --help` lists every option.

A configuration sharded with FSDP (the Qwen3-4B models) trains with one
process per GPU, `uv run torchrun --standalone --nproc-per-node=3 --no-python
blackwell-ita train-gold --run qwen`; started as one process it trains on
one GPU, or the CPU. `src/blackwell_ita/distributed.py` makes that choice.

| Command       | What it does                                                                                     | Needs                    |
| ------------- | ------------------------------------------------------------------------------------------------ | ------------------------ |
| `data`        | Question splits, deliberation groups, candidate pools and the groups' deliberation winners       | Claude API key           |
| `train-gold`  | Trains the run's gold on human rankings                                                          | GPU                      |
| `score-gold`  | The gold's preferences on every pool, its win rates against the winners, its paper-split metrics | GPU                      |
| `train-proxy` | Trains one proxy on the gold's preferences                                                       | GPU                      |
| `score-proxy` | One proxy's preferences on the test and paper pools                                              | GPU                      |
| `results`     | Result tables for one split (`--split test` or `paper`), uploaded and printed                    | CPU only                 |
| `rob`         | RoB sweep over local proxy and gold NPZs, written as CSV to stdout                               | CPU only, no hub access  |
| `sync`        | Uploads what offline jobs wrote to `$BLACKWELL_ITA_LOCAL_HUB`, then caches every run's model weights and hub files for them | Internet |
| `jobs`        | A run's Slurm jobs, or the smoke jobs, one a line, for `slurm/submit.sh`                         | Nothing                  |
| `smoke`       | A few full-length training steps and a scoring batch for one model, measuring GPU memory         | GPU                      |

Every hub command needs a Hugging Face token with write access to the
`blackwell-ita` organisation (`hf auth login`, or `HF_TOKEN`). The Llama
proxies are gated: the token's account must have accepted Meta's licence.
`data` reads `ANTHROPIC_API_KEY`, here from `.env`. Training logs to Weights &
Biases (`wandb login`).

Each command skips work whose output is already on the hub, so a stopped
command resumes where it left off when rerun. Training saves its full state
(weights, AdamW state, random number generators, step, best weights so far)
to local disk at every validation, under `$BLACKWELL_ITA_STATE_DIR` (default
`~/.cache/blackwell-ita/training-state`), and resumes from it; the state is
deleted once the checkpoint is uploaded. `data` never regenerates the
candidate pools once they are uploaded.

**Provenance.** Every trained model has an identity: a hash of its
configuration and of the identities of the models whose labels it learned
from (a proxy's gold), then a hash of its weights. The checkpoint and its
metrics record it. Every score file, metrics table and result table records
the identities of the models it came from, and is rebuilt from scratch, never
reused or added to, when they no longer match. A proxy trained on an older
gold's labels counts as untrained. Resumable training state records the
configuration hash and is discarded, with a message, when it no longer
matches. Settings that only say how a job runs (`micro_batch_size`,
`sharding`, `gpu_count`, `scoring_batch_size`, the state save interval)
are left out of the hash, so changing them after a smoke test keeps a
model and its state. Files from before identities were recorded count as
current only alongside models from before then too.

**Retraining** a model from scratch: delete its checkpoint and metrics from
the hub, then rerun the pipeline (on Sulis: `slurm/sync.sh`, then
`slurm/submit.sh`). Everything downstream of it, scores, proxies and
results, rebuilds by itself. For example, for the `qwen` run's gold:

```sh
hf repos delete-files blackwell-ita/reward-models \
    habermas-qwen-gold/qwen3_4b_pairwise_gold.pt \
    habermas-qwen-gold/qwen3_4b_pairwise_gold_metrics.parquet
```

Changing a setting a model learns from, in `runs.py`, retrains it the same
way, with nothing to delete.

## Artifacts on the hub

Data, scores and results live in the dataset repository
[`blackwell-ita/artifacts`](https://huggingface.co/datasets/blackwell-ita/artifacts),
checkpoints and training metrics in the model repository
[`blackwell-ita/reward-models`](https://huggingface.co/blackwell-ita/reward-models).

| Prefix                   | Repository    | Holds                                                                                       |
| ------------------------ | ------------- | ------------------------------------------------------------------------------------------- |
| `habermas-gold`          | artifacts     | Shared data: `rankings`, `groups`, `candidates`, `winners` (parquet)                        |
| `habermas-gold`          | artifacts     | `gemma` run: `gold_{split}.npz`, `gold_{split}_winner.npz`, `proxy_{split}_{proxy}.npz`, `{table}_{split}.parquet` result tables |
| `habermas-gold`          | reward-models | `gemma` run: gold checkpoint and metrics                                                    |
| `habermas-selector`      | reward-models | `gemma` run: proxy checkpoints and metrics                                                  |
| `habermas-qwen-gold`     | both          | `qwen` run: as `habermas-gold` for the `gemma` run, without the shared data                 |
| `habermas-qwen-selector` | reward-models | `qwen` run: proxy checkpoints and metrics                                                   |

The shared data sits under `habermas-gold` because it predates named runs.

## Sulis

The final retrain of both runs is set up for the
[Sulis](https://sulis-hpc.github.io) cluster's A100 nodes, three 40 GB GPUs
each, through the scripts in `slurm/`:

| Script            | Where      | Purpose                                                                 |
| ----------------- | ---------- | ----------------------------------------------------------------------- |
| `env.sh`          | sourced    | Paths under `$BLACKWELL_ITA_WORK`, partitions, the offline job settings |
| `setup.sh`        | login node | One time: installs uv, syncs the locked environment, logs in            |
| `sync.sh`         | login node | Uploads the jobs' results, caches model weights and hub files, syncs wandb |
| `submit.sh`       | login node | Queues a run's stages in dependency order, or the smoke jobs            |
| `stage.sbatch`    | job        | Runs any one stage or smoke test, under torchrun when it has several processes |

**Offline jobs.** The compute nodes are assumed to have no internet, and the
login nodes allow downloads but no compute. So `sync.sh` fills the Hugging
Face cache (`$HF_HOME`), jobs run with `HF_HUB_OFFLINE=1`, and every upload
a job makes lands instead in a local mirror of the hub,
`$BLACKWELL_ITA_LOCAL_HUB`, which later stages read first. `sync.sh` uploads
the mirror, and syncs the offline wandb runs, from the login node. One path
for everything, and nothing is lost if the network or the hub is down.

A file in the mirror hides the hub's copy, so `sync.sh` empties the mirror
of what it uploaded, after refreshing the cache from the hub: from then on
jobs read the hub's copy, and any later change to it, from the cache. The
cache only knows the hub as of its last refresh, so rerun `sync.sh` after
anything changes on the hub from elsewhere. It always fetches both runs'
files: offline, a file the last refresh skipped reads as missing.

**Memory**, at 2048 tokens, as the smoke jobs measure it:

| Model                     | Training                                                                  | Scoring              |
| ------------------------- | ------------------------------------------------------------------------- | -------------------- |
| Gemma 4 31B gold, LoRA    | 3 GPUs, layers split by `device_map`, ~21 GB weights each, 8 x 1 sequence | same split, batch 8  |
| Qwen3-4B, full fine-tune  | 3 GPUs, FSDP2: 64 GB of fp32 weights and AdamW state, ~21 GB each, 2 x 2 sequences per GPU | 1 GPU, bf16 |
| Llama-3.2-1B, full fine-tune | 1 GPU: 20 GB of fp32 weights and AdamW state, 3 x 4 sequences          | 1 GPU, bf16          |

Full fine-tuning keeps fp32 weights, gradients and two AdamW moments, 16
bytes a parameter; activations add a few GB with gradient checkpointing, and
AdamW's temporaries up to ~5 GB. The Gemma gold's ~62 GB of frozen bf16
weights fit no one GPU, so its layers are split, one GPU computing at a
time, which is simpler than sharding a frozen base; 4-bit QLoRA stays in
reserve should it not fit. Batches stay at 8 (Gemma) and 12 pairs per
optimizer step whatever the hardware: each configuration's `micro_batch_size` sets the micro-batches and
gradient accumulation makes up the rest.

**Resuming.** A stage job is requeued ten minutes before its time limit and
after preemption, and picks up where its last saved state left it: training
from its last validation (every 1000 steps, or every 100 for the Gemma gold),
scoring from its last 10 pools. Resubmitting a run does the same, and stages
already done finish in seconds.

### One-time setup

On a login node:

```sh
git clone <this repository> blackwell-ita && cd blackwell-ita
echo 'export SULIS_ACCOUNT=suxxx-yourproject' >> ~/.bashrc && source ~/.bashrc
bash slurm/setup.sh                 # uv, the environment, hf and wandb logins
bash slurm/sync.sh                  # ~75 GB of weights, plus the data
```

Everything goes under `~/blackwell-ita-work` unless `BLACKWELL_ITA_WORK` says
otherwise. The hub must already hold the shared data (`blackwell-ita data`,
which needs the Claude API, so run it elsewhere). A model whose checkpoint is
already on the hub, trained with its current settings, is not retrained; see
Retraining above.

### Smoke test

```sh
bash slurm/submit.sh smoke                      # one gpu-devel job per model
squeue --me                                     # wait for them to finish
column -t -s $'\t' ~/blackwell-ita-work/smoke.tsv
```

Each model gets a `train` and a `score` row. Check:

- The head of each log in `~/blackwell-ita-work/logs/` prints the driver
  version and `cuda available: True`. If CUDA is unavailable the driver is
  too old for the CUDA 12.6 build of torch: point `[tool.uv.sources]` in
  `pyproject.toml` at an older wheel index (`cu124` matches Sulis's own
  PyTorch module), `uv lock`, and rerun `setup.sh`.
- The log's `CPUs available` line shows 42 per GPU, the job's CPUs as seen
  from inside its `srun` step.
- `peak_gib_per_gpu` stays below about 36 on every GPU, leaving headroom on
  the 40 GB cards for fragmentation and for longer evaluation batches. If a
  `train` row is too high, halve that model's `micro_batch_size` in
  `runs.py` (gradient accumulation adapts); if a `score` row is, halve its
  `scoring_batch_size`. A model missing from the table ran out of memory or
  failed: its log says which.
- `seconds` is the time of one optimizer step. Times the steps in an epoch
  (training pairs, doubled by order swaps, over the batch size) it gives the
  training time; a stage longer than 48 hours requeues and carries on, but
  costs queue time.
- `state_save_seconds` and `state_load_seconds` are the cost of each
  resumable save, about 64 GB for a 4B model.

### A full run

```sh
bash slurm/submit.sh qwen    # train-gold, score-gold, then per proxy train and score, then results
bash slurm/submit.sh gemma   # independent of qwen, so both can queue at once
squeue --me
bash slurm/sync.sh           # after the results jobs, or any time to share progress
```

`score-gold` scores the train, validation and test pools the proxies train
on and are tested on; `score-gold-paper` scores the paper split alongside the
proxies, for `results` only. `submit.sh` prints each job's ID; its log is
`~/blackwell-ita-work/logs/<run>-<stage>-<job id>.out`, and the `results`
log ends with the result tables. If a job fails, the jobs after it never
start: `scancel` them, fix the cause, and run `submit.sh` again. For the
paper split once the analysis is frozen:

```sh
sbatch --account="$SULIS_ACCOUNT" --partition=compute --cpus-per-task=16 \
    --time=8:00:00 --output="$HOME/blackwell-ita-work/logs/%x-%j.out" \
    slurm/stage.sbatch results --run qwen --split paper
```

## Development

Reading order: `runs.py` defines the experiment, `cli.py` and `pipeline.py`
its stages. `habermas.py` turns the Habermas Machine data into groups,
candidate pools and training pairs; `batches.py`, `models.py` and
`training.py` train a reward model on them, placed by `distributed.py`;
`scoring.py` turns a trained model into preference tensors. `selection.py`
picks a mixture over a pool from a tensor, and `evaluation.py` grades it on
the gold; `rob.py` is the RoB sweep. `hub.py` keeps every file on the hub,
with its provenance.

The checks CI runs:

```sh
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

Type checks are not in CI: `uv run basedpyright src tests` needs more than
4 GB of memory, so on a small machine check the files you changed one at a
time.
