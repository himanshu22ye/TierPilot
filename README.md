# InferPilot

InferPilot will use simulated inference to study when a more expensive language model improves accuracy enough to justify its compute cost. The setup exercise runs locally without language models.

## Setup with Conda

Use Python 3.11 in a dedicated Conda environment. Open PowerShell in the project root. Replace the example prefix with your existing environment path. Run Git initialization only for a new repository.

```powershell
git init -b main
conda activate ..\conda_env\inferpilot
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
python -c "import inferpilot, gymnasium, stable_baselines3, torch, yaml; from sb3_contrib import MaskablePPO; print(torch.ones(1, device='cpu'))"
python -m pip check
python -m pytest -q
```

Gymnasium provides the game. Stable-Baselines3 and sb3-contrib provide PPO and MaskablePPO. Install the pinned PyTorch build first from the CPU wheel index. PyYAML reads the seed and pytest runs two scripted episodes.

## Walk through one episode

In the deterministic 4 by 4 FrozenLake game, the current tile is the state. An action moves the player. Each move gives a reward and a new state. An episode runs from reset until the goal, a hole or a time limit.

Start on tile 0. Follow the first test in tests/test_setup.py.

| Action | Down | Down | Right | Down | Right | Right |
|---|---:|---:|---:|---:|---:|---:|
| Tile | 4 | 8 | 9 | 13 | 14 | 15 |
| Reward | 0 | 0 | 0 | 0 | 0 | 1 |

Tile 15 is the goal. The total reward is 1. In the second test, moving down then right lands on tile 5, a hole. The episode ends with zero reward.

In a Markov decision process (MDP), the current state and action determine the distribution of the next state and reward. A policy chooses actions from observations. Policy gradients use previous episodes to make actions with better than expected outcomes more likely. PPO clips its training objective to discourage large policy changes. These tests use fixed moves and do no training.

## Connect the game to routing

A contextual bandit picks once per question. A sequential policy can use evidence from one call to decide what to do next. Action masking removes illegal choices, such as stopping before any answer exists.

Imagine calling the small model for 0.2 cost units, verifying for another 0.3 and stopping. Verification adds evidence while keeping the original answer. At a penalty weight of 0.1, the two calls earn -0.02 and -0.03. If the evaluator finds the answer correct, stopping earns 1, for a total of 0.95. The policy never sees the reference answer.

Self-check: Explain each decision, what becomes visible after verification and how the total changes for an incorrect answer.

## Later GPU runs

Keep split manifests and reference answers locally. Transfer the generation code, configuration, IDs and questions to a free Kaggle or Colab GPU. Save completed output shards and a run manifest to persistent storage. Download them into data/ and check IDs, revisions and settings against the local manifests before CPU replay. Keep datasets, credentials and checkpoints out of Git.


## Phase 1 pilot

Use the free Colab GPU runtime for generation. Review the [3B research license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) before use. From the project root, package the pilot source for the notebook.

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
python -m zipfile -c artifacts/pilot_source.zip requirements-gpu.txt configs src
```

Open `notebooks/generate_pilot.ipynb` in Colab and upload the source archive when prompted. The local standalone export `artifacts/gsm8k_pilot.ipynb` embeds the same source and skips this upload. Both start from the pinned dataset and original reasoning prompt. No previous Drive run is required.

1. Select a fresh T4 runtime and run the setup cells. The default greedy batch size is 4. Use 1 for serial generation. Verification always runs individually with a question-specific seed.
2. Check the six outputs of the two-question smoke test. Run the 25-question throughput check and save `batch_summary.json`. Compare the same 25 questions against the serial baseline of 592.05 generation seconds and 9/9/15 correct small/verify/large answers. Batch seconds are apportioned across questions for throughput estimates.
3. Stop for review. The full pilot is disabled by default. Only after selecting the configuration, set `run_full_pilot = True` to finish all 200 questions.

Drive checkpoints are under `MyDrive/InferPilot/reasoning_batch_4` for the default run. Resume with matching hardware, versions and configuration. Never combine serial, batched or concise-prompt caches.

Download gsm8k_pilot_results.zip and extract it into a fresh data/pilot folder. With local dependencies installed, run `python -m inferpilot.pilot` to rebuild the scored cache, results.json and review.csv in data/pilot_rescored. The original files stay in data/pilot. A truncated response must have a complete boxed value to count. Missing answers receive zero credit. Keep manual notes separate because each run regenerates both files. Check all 30 sampled questions against the three outputs, including parsing and truncation. The report estimates generation time and relative compute. The oracle uses hindsight and cannot be deployed.
