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

| Command       | What it does                                                                                     | Needs                    |
| ------------- | ------------------------------------------------------------------------------------------------ | ------------------------ |
| `data`        | Question splits, deliberation groups, candidate pools and the groups' deliberation winners       | Claude API key           |
| `train-gold`  | Trains the run's gold on human rankings                                                          | GPU                      |
| `score-gold`  | The gold's preferences on every pool, its win rates against the winners, its paper-split metrics | GPU                      |
| `train-proxy` | Trains one proxy on the gold's preferences                                                       | GPU                      |
| `score-proxy` | One proxy's preferences on the test and paper pools                                              | GPU                      |
| `results`     | Result tables for one split (`--split test` or `paper`), uploaded and printed                    | CPU only                 |
| `rob`         | RoB sweep over local proxy and gold NPZs, written as CSV to stdout                               | CPU only, no hub access  |

Every hub command needs a Hugging Face token with write access to the
`blackwell-ita` organisation (`hf auth login`, or `HF_TOKEN`). The Llama
proxies are gated: the token's account must have accepted Meta's licence.
`data` reads `ANTHROPIC_API_KEY`, here from `.env`. Training logs to Weights &
Biases (`wandb login`).

Each command skips work whose output is already on the hub, so a stopped
command resumes where it left off when rerun. `data` never regenerates the
candidate pools once they are uploaded.

## Artifacts on the hub

Data, scores and results live in the dataset repository
[`blackwell-ita/artifacts`](https://huggingface.co/datasets/blackwell-ita/artifacts),
checkpoints and training metrics in the model repository
[`blackwell-ita/reward-models`](https://huggingface.co/blackwell-ita/reward-models).

| Prefix                   | Repository    | Holds                                                                                       |
| ------------------------ | ------------- | ------------------------------------------------------------------------------------------- |
| `habermas-gold`          | artifacts     | Shared data: `rankings`, `groups`, `candidates`, `winners` (parquet)                        |
| `habermas-gold`          | artifacts     | `gemma` run: `gold_{split}.npz`, `gold_{split}_winner.npz`, `proxy_{split}_{proxy}.npz`, result tables |
| `habermas-gold`          | reward-models | `gemma` run: gold checkpoint and metrics                                                    |
| `habermas-selector`      | reward-models | `gemma` run: proxy checkpoints and metrics                                                  |
| `habermas-qwen-gold`     | both          | `qwen` run: as `habermas-gold` for the `gemma` run, without the shared data                 |
| `habermas-qwen-selector` | reward-models | `qwen` run: proxy checkpoints and metrics                                                   |

The shared data sits under `habermas-gold` because it predates named runs.

## Sulis

To be written: Slurm scripts and multi-GPU training for the Sulis cluster.

## Development

```sh
uv run ruff check . && uv run ruff format --check . && uv run basedpyright src tests && uv run pytest -q
```
