# InferPilot — Project Plan

Budget-aware LLM inference routing with reinforcement learning and optional response-cache optimization

| Field | Value |
|---|---|
| Status | Phase 0 technical checks passed. Full batched pilot verified. Free GPU capacity remains unconfirmed. |
| Target | Research-oriented, reproducible ML engineering portfolio project |
| Timeline | 28 days core; 33–34 days including Phase 8, at 3–4 hours/day (estimate; GPU quota may affect it) |
| Budget | ₹0; no paid APIs or paid compute |
| Local | Windows/VS Code or WSL; CPU development, training and evaluation |
| Remote | Kaggle or Colab free GPU for frozen LLM generation |

## 1. Problem and objective

A small LLM is inexpensive but may answer difficult questions incorrectly. A larger LLM is more capable but costs more to run. Always choosing the large model wastes compute on easy questions; always choosing the small model sacrifices accuracy.

InferPilot learns when to use a small model, buy an additional verification sample, escalate to a larger model, or stop. It optimizes answer accuracy versus estimated inference compute, without knowing the reference answer at decision time.

**Research question:** Does a sequential reinforcement learning controller provide a measurable accuracy–compute advantage over one-step supervised routing, one-step contextual-bandit-style routing, and strong heuristic and supervised sequential cascades under different compute-cost preferences and matched mean compute budgets?

**Why RL is being tested:** A one-step classifier may be sufficient for choosing between two models. InferPilot instead observes a small-model answer, can pay for additional verification evidence, and then decides whether to accept or escalate. Each action changes the available information, cumulative cost and subsequent legal actions. PPO is a candidate solution, not a prerequisite for sequential decision-making. The shallow decision tree also admits simpler supervised decision policies; those must be tested fairly.

**Hypothesis:** Adaptive verification and escalation can improve accuracy at a given mean compute cost; PPO adds value only if it improves on the strongest comparable non-RL sequential policy. A negative result is acceptable. Do not force an RL advantage or invent performance claims.

### Scope

- Core: two frozen instruction-tuned LLMs, GSM8K, cached inference, Gymnasium environment, MaskablePPO, meaningful baselines, held-out evaluation, replay CLI.
- If compute/time allows: ablations, SVAMP out-of-distribution evaluation, small live-inference experiment.
- Phase 8 (optional after the core): exact and semantic response caching with cache-aware routing; evaluated separately from GSM8K.
- Later extensions: live API, UI, additional models/tasks, hard per-request budgets. The core evaluates several cost preferences (lambda) and matched mean compute targets, not guaranteed hard per-request budgets; do not claim hard-budget enforcement from a cost penalty alone.
- Out of scope: LLM fine-tuning, training LLMs from scratch, paid model APIs, multi-agent frameworks, external database infrastructure, cloud deployment, distributed inference.

## 2. System architecture

```mermaid
flowchart TD
    D[Dataset and locked splits] --> G[GPU generation notebook]
    G --> C[Versioned generation cache]
    Q[Question and observed features] --> P[Baseline or PPO policy]
    P -->|Choose action| E[Gymnasium replay environment]
    C --> E
    E -->|Only newly observed signals and cost| P
    E -->|STOP: selected answer| R[Evaluator]
    D -->|Reference answer: evaluator only| R
    R --> M[Accuracy, cost, reward and trajectories]
    M --> T[Comparison report and curves]
```

The environment exposes only information acquired through executed actions. During training it receives a terminal correctness reward from a scoring function. During evaluation and deployment correctness is not an input to decisions. Replay stands in for actual LLM calls; it is not live model training.

Use a small lookup backend first. A live backend, if implemented, should use the same action semantics and frozen generation settings. Do not build a framework for multiple providers.

## 3. Technical stack and workload

| Component | Tool |
|---|---|
| Language | Python 3.11 (3.12 if dependency smoke test passes) |
| Data | Hugging Face Datasets, pandas, Parquet/pyarrow |
| Inference | PyTorch + Transformers on free GPU |
| RL | Gymnasium, Stable-Baselines3, sb3-contrib MaskablePPO |
| ML baselines | scikit-learn, NumPy |
| Plots & tests | Matplotlib, pytest |
| Config and artifacts | YAML, JSON manifests, Parquet, model checkpoints |

Model shortlist:

- Small: Qwen/Qwen2.5-0.5B-Instruct.
- Large: Qwen/Qwen2.5-3B-Instruct (review model license before use; research conditions may apply).
- Fallback: Qwen/Qwen2.5-1.5B-Instruct, if the pair has enough measurable quality separation.
- Freeze model revisions, tokenizer, prompt template and decoding configuration after the pilot. Recheck licenses for the chosen revisions. Use Transformers rather than adding vLLM unless justified by measured runtime.

### Where to work

| Laptop (CPU) | Kaggle/Colab (GPU) |
|---|---|
| Dataset selection, parser, cache validation, feature engineering | Load models and generate outputs + token/confidence statistics |
| Replay environment, tests, baselines, PPO | Resume interrupted generation jobs |
| Evaluation, plotting, CLI, documentation | Optional small fresh-inference check |

Use Python modules for reusable logic; use notebooks only for GPU execution and quick exploration. Transfer the generated Parquet shards and manifests back to the laptop. PPO uses cached outputs, not a GPU or model API.

## 4. Experimental data and generation

### Splits

| Split | Dataset | Size |
|---|---|---:|
| Pilot | GSM8K train | 200 |
| Controller train | GSM8K train | 1,200 minimum; 2,000 target including pilot |
| Validation | GSM8K train | 300 |
| Final test | GSM8K official test | 1,319; preselected 500 fallback |
| Optional shift | SVAMP | 200–300 |

Create stable IDs and seeded split manifests (seed 42). Reserve validation and test before experimenting. The pilot may join training only, not validation or test. Check duplicate/normalized question overlap across splits; document any exclusions. Never tune on final test or shift results. Choose full test vs fallback based on available compute before opening test scores.

### Outputs per question

1. `small`: greedy small-model generation.
2. `large`: greedy large-model generation with the same task prompt, independent of the small answer.
3. `verify`: one extra sampled small-model generation (temperature 0.7, reproducible per-question seed). Compare parsed numeric answers; agreement is evidence, not proof.

Start with max_new_tokens=256; count truncation and parse failures rather than silently retrying them. Use a common answer-format instruction (e.g. final answer on a separate line). Parse numeric answers carefully (signs, commas, decimals, fractions); test ambiguous/malformed cases. Final matching uses exact normalized numeric equality or a documented tolerance fixed in the pilot. Review 30 pilot cases manually. VERIFY informs the policy but does not replace the selected answer.

Compute: around 3,619 core questions at target scale, about 10,857 generations (pilot included). Optional 250 shift questions add 750 generations. If VERIFY is removed, generate only two outputs per question for the frozen experiment.

Estimate GPU hours = (pilot GPU seconds / pilot question count) × target questions / 3600 × 1.3. Record batch size, dtype, hardware, elapsed time and failures. Use resumable shards of 25–50 questions; skip existing valid keys. If quota is insufficient, first reduce training to 1,200, then use the preselected test fallback, then skip shift/live experiments. Never mix caches generated with incompatible configs.

## 5. Generation cache and information boundaries

The generation cache below stores precomputed outputs for replay training and evaluation. It is not a serving-time response cache. Phase 8 introduces a separate response cache that can avoid an otherwise necessary LLM call.

| Artifact | Key | Required contents |
|---|---|---|
| questions.parquet | dataset, question_id | split, question text |
| references.parquet | dataset, question_id | normalized reference answer (scoring only) |
| generations/*.parquet | dataset, question_id, generation_type, config_id | text, parsed answer, input/output tokens, mean generated-token log-probability, parse/truncation flag, elapsed timing |
| manifest.json | config_id | model/dataset revisions, prompts, decoder settings, versions, seed, hardware, dtype |
| episodes.parquet | run_id, method, seed, lambda, question_id | action sequence, selected answer/model, cost, correct, reward |

Store parseable empty/failure outcomes explicitly; don't confuse missing cache rows with wrong answers. Retry technical failures only. Validate required fields, uniqueness, exact coverage and manifest compatibility before use.

The policy cannot access reference answers, correctness, question IDs as features, future answers, or statistics from unexecuted actions. The evaluator computes labels/rewards; training baselines may learn from training labels but must use only observable features at inference. Do not put evaluation correctness in Gym observation or policy-visible info. Fit feature transformers on controller training data only.

## 6. RL environment

One episode is one question. The action set is fixed; illegal actions are masked. At most four actions are possible, including STOP.

| Stage | Valid actions |
|---|---|
| Start | CALL_SMALL, CALL_LARGE |
| Small answer available | STOP, VERIFY, CALL_LARGE |
| Verified small answer | STOP, CALL_LARGE |
| Large answer available | STOP |

CALL_LARGE replaces the selected answer with the independent large answer. VERIFY updates evidence only. No repeated calls or loops. If the pilot rejects VERIFY, remove it from allowed actions consistently across all methods.

Observations (fixed-size numeric vector, with stage and availability flags):
- Question length and token length; optional train-fitted TF-IDF/SVD (~32 dimensions) for question difficulty.
- Stage, previous action flags, steps and cumulative cost.
- After a call: generated token count, mean generated-token log-probability, parse and truncation flags.
- After VERIFY: agreement/disagreement/unparseable plus availability flag.
- Fill not-yet-visible fields with fixed sentinel/default values, not hidden cache data.

### Cost model and reward

Use an explicit, reproducible token-weighted model-size proxy. For each paid call:

```
raw_cost = model_parameter_count * (input_tokens + output_tokens)
cost = raw_cost / mean_large_raw_cost_on_training_split
reward(call) = -lambda * cost
reward(STOP) = 1 if final answer is correct else 0
episode_return = correct - lambda * total_cost
```

VERIFY incurs the cost of a complete extra small-model call. Compute the normalizer once on training generations and reuse everywhere. This is a relative compute proxy, not exact FLOPs, money, energy or latency; prefill and decoding have different real costs. Log tokens and timing separately. Report batch throughput as throughput, not request latency. With gamma=1, the sum of rewards equals the objective.

### PPO configuration

- MaskablePPO, MlpPolicy, [64, 64] hidden layers, CPU.
- Start with 50,000 environment steps, increase up to 100,000 if validation warrants it.
- Seeds 42, 43, 44 for final runs; development may use 42 only.
- Candidate lambda values: 0.05, 0.1, 0.2, 0.3, 0.5, 0.7. Primary lambda=0.3 unless a different value is justified by pilot evidence and locked before main experiments.
- Select checkpoints based on validation return; use action masks for both training and evaluation.
- Keep hyperparameter search small, record settings, and compare overfitting and action distributions.

The simulator is finite-horizon and replay-based. Full cached branch feedback is available to training algorithms, but policies see only the chosen branch in an episode. Since the tree is shallow, simpler methods may match or outperform PPO.

## 7. Baselines and evaluation protocol

All methods use identical prompts, frozen cache, splits, final-answer selection and cost definitions. Train/tune on train/validation only. Baselines must obey the same action restrictions.

| Method | Description |
|---|---|
| Always small / always large | Fixed lower-cost and higher-capability reference points |
| Random one-shot mixture | Cost-matched random choice of small versus large; analytical expected accuracy |
| Threshold cascade | Call small; stop if confidence passes a validation-selected threshold, else escalate |
| Supervised router | Predict expected correctness of small vs large from question features; choose by utility |
| **Supervised sequential cascade (mandatory)** | Train stage-specific correctness/action-value estimators from training cache; choose legal action by expected future utility, including VERIFY when enabled |
| Hindsight oracle | Best attainable utility/path per question with labels and future outputs; diagnostic only |
| One-step contextual decision baseline (mandatory) | Estimate the reward of each initial model call from question features; select the model with the higher expected correctness minus compute cost. The supervised expected-utility router can implement this full-feedback offline baseline; do not duplicate it with an equivalent algorithm or claim online bandit learning. |

For the mandatory supervised sequential baseline, start with simple logistic regression or fitted action-value regression. Fit backwards from the verified-small stage to the unverified-small stage and then the initial routing stage, using training-cache outcomes to estimate expected downstream utility. At each stage, use only features actually acquired and choose among the same legal actions as PPO. For STOP, estimate the probability that the current answer is correct; for CALL_LARGE and VERIFY, subtract the incremental call cost and estimate continuation utility. When building continuation targets from fitted policies, use out-of-fold training predictions (or a separate training fold) to avoid optimistic target leakage. Tune on validation only. Do not use per-question hindsight-optimal paths as runtime labels or expose future outcomes as features. The separate hindsight oracle remains a diagnostic upper bound.

Avoid a straw-man comparison: the baseline must be allowed the same VERIFY evidence, confidence features, escalation options and cost accounting as PPO. The initial supervised expected-utility router is a strong full-feedback one-step comparator, but is not a substitute for the sequential baseline. If verified and unverified states are both available, log the decisions separately and compare whether verification improves final utility relative to a policy without that option.

### Metrics and success criteria

Primary metric: held-out accuracy at matched mean compute cost (preselected primary lambda). Compare against the random small/large mixture; this is a minimum bar, not evidence that RL is needed.

For small/large average costs cS,cL and policy cost cP, when cS < cL and cS <= cP <= cL:

```
p = (cP - cS) / (cL - cS)
mix_accuracy = (1 - p) * small_accuracy + p * large_accuracy
```

This is the expected accuracy of random routing at that mean cost, not an exact per-question budget. If costs are outside that range, do not extrapolate or silently clamp: report non-comparability and use direct utility/Pareto comparisons. Choose comparison settings without test tuning.

Report accuracy, absolute percentage-point differences, mean cost and saving vs always-large, token counts, mean return, path/action frequencies, parse failures, sample size, and variation across seeds. Plot the cost–accuracy frontier across lambda settings. Use paired bootstrap over the same test question IDs (e.g. 2,000 replicates, seed 42); recompute matching costs in each replicate when valid and disclose invalid/out-of-range replicates. Report 95% intervals, including uncertainty in comparisons. Aggregate PPO seed results transparently; do not cherry-pick the best test seed.

- Primary success: positive accuracy improvement over comparable random routing, with 95% paired interval above zero.
- RL-specific claim: only if PPO beats the strongest comparable non-RL method (including the mandatory supervised sequential cascade) at matched mean compute cost or on preselected utility, with paired confidence intervals supporting the improvement. Also report results for all locked lambda settings; do not select a favorable test operating point retrospectively. If the sequential baseline matches or beats PPO, conclude that sequential inference may help but RL was not shown to be necessary.
- Stretch: at least 20% cost reduction vs always-large, with at most 2 percentage points accuracy loss. Not a promised outcome.
- Optional ablations: disable VERIFY; remove confidence signals; optionally remove question embedding features. Retrain and use identical evaluation.
- Optional shift: frozen methods on SVAMP, no retuning. Fresh inference: 30–50 separately reserved unseen questions, compare actual behavior with replay; do not label replay as live.

## 8. Proposed repository structure

Create only files needed for the active phase; the tree shows the intended final layout.

```text
InferPilot/
├── AGENTS.md
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt                # local CPU tools
├── requirements-gpu.txt            # generation dependencies
├── .gitignore
├── configs/
│   ├── pilot.yaml
│   └── experiment.yaml
├── notebooks/
│   └── generate_pilot.ipynb
├── src/
│   └── inferpilot/
│       ├── __init__.py
│       ├── data.py                  # splits and IDs
│       ├── scoring.py               # parser and correctness
│       ├── inference.py             # frozen model generation
│       ├── cache.py                 # generation-cache validation and lookup
│       ├── response_cache.py        # Phase 8 only: exact/semantic response lookup
│       ├── features.py              # observable features
│       ├── environment.py           # Gymnasium environment
│       ├── baselines.py
│       ├── train.py
│       ├── evaluate.py
│       └── demo.py
├── tests/
├── data/                            # generated cache and splits; ignored
├── artifacts/                       # checkpoints and run logs; ignored
└── reports/
    ├── results.md                   # core experiment
    ├── cache_results.md             # Phase 8 only
    └── figures/
```

Run from repository root (e.g. `python -m pytest`); set up a straightforward editable package or documented module path in Phase 0. Version control configs, code, tests, small synthetic fixtures and compact reports; ignore large data, weights, caches, virtual environments and secrets. Keep AGENTS.md and private planning files out of the public repository as previously requested; retain a concise public README and reproducibility instructions. Publish sample generated data only if permitted by licenses.

## 9. Implementation phases and acceptance criteria

### Phase 0 — Setup and RL foundations (days 1–4) | Local CPU

- [x] Initialize repository, dependency files, minimal configuration, packaging and .gitignore.
- [x] Run a Python/import smoke test and one pytest fixture.
- [ ] Learn state/action/reward, MDPs, policy gradients, PPO, masking and contextual bandits. Try a small Gymnasium environment as a learning exercise.
- [x] Document setup/run commands and how data will move between local and GPU environments.

Gate: clean setup works. The learner walkthrough is deferred until project completion by user request. No LLM calls yet.

### Phase 1 — Dataset and pilot inference (days 5–7) | Local + GPU

- [x] Implement deterministic split selection, numeric parsing and synthetic tests.
- [x] Create and verify the reserved GSM8K split manifests on real data.
- [x] Prepare the Transformers runner and resumable Colab notebook.
- [x] Verify all six outputs for the first two reserved pilot questions in the returned GPU archive.
- [x] Confirm the two-question GPU smoke run via smoke.json and all six matching outputs.
- [x] Generate three outputs per pilot question, capture timing/tokens/log-probabilities; inspect 30 cases.
- [x] Measure small/large accuracy, estimated compute, oracle headroom, cross-validated error-detection AUROC using available signals, and generation quota estimate.
- [x] Record pilot results; decide model pair and whether VERIFY stays.

**Review on 2026-12-31** | The three numerical targets passed on the corrected pilot. Available T4 hours remain unverified. The projection for 3,619 questions is 29.59 hours including the pilot, or 27.95 remaining with compatible reuse. No validation or test scores were opened.

- [x] Reproduce the corrected report, eight Parquet shards, 90 review rows and the paired 25-question summary from saved outputs.
- [x] Validate all 600 batched outputs against checkpoints and reproduce the full pilot metrics.
- [ ] Verify the available GPU budget against the chosen dataset size before scaling.

- [x] Restore the original reasoning prompt and pinned dataset/model revisions in the standalone workflow.
- [x] Test spaced signed numbers and incomplete arithmetic. Check consistency against all 675 saved outputs.
- [x] Prepare a separate batched throughput trial and verify its local mechanics.
- [x] Install and verify the missing local data dependencies in the inferpilot environment.
- [x] Measure throughput, truncations and accuracy on a T4 before choosing to adopt batching.

Gate: prefer large–small accuracy gap ≥15 pp, oracle able to reach always-large accuracy at ≤60% of its mean cost (diagnostic target), error-detection AUROC ≥0.70, and feasible GPU hours. These are pilot targets, not guaranteed gates: if AUROC 0.65–0.70 note risk; below 0.65 test a limited alternative or remove VERIFY. If the gap/headroom is weak, try the fallback pair or narrow claims. Rerun pilot after material model/settings changes. Stop and document if no viable setup; don't silently proceed.

### Phase 2 — Main cache and features (days 8–10) | GPU + local

- [ ] Lock model revisions, decoding, splits, cost formula and candidate experiment settings.
- [ ] Generate main cache in resumable shards; use dummy fixtures for local development.
- [ ] Implement cache validation and observable feature extraction; fit transformers on train only.
- [ ] Confirm final test manifest and generation coverage without viewing test performance.

Gate: unique complete compatible cache, deterministic split assignments, no hidden features and reproducible cost normalization.

### Phase 3 — Replay environment (days 11–13) | Local CPU

- [ ] Implement reset/step, fixed observations, action masks, cost and reward accounting.
- [ ] Separate scoring from observation construction; enforce stage transitions.
- [ ] Test every legal trajectory, invalid transitions, terminal state, reproducible reset and hidden-data noninterference with synthetic fixtures.

Gate: environment API checks and pytest pass; manual episode returns equal exact formula.

### Phase 4 — Baselines (days 14–16) | Local CPU

- [ ] Implement fixed policies, random mix, threshold cascade, the supervised expected-utility router (one-step contextual decision comparator), mandatory supervised sequential cascade, and hindsight oracle.
- [ ] Fit on train; tune thresholds/models on validation.
- [ ] Compare validation accuracy, cost and utility, verify against hand calculations.

Gate: fair shared evaluator, reproducible baseline runs, initial validation frontier, and a functioning supervised sequential cascade using the same permitted actions and signals as PPO. Do not proceed to PPO with only weak one-step or fixed baselines.

### Phase 5 — PPO controller (days 17–20) | Local CPU

- [ ] Train primary lambda with masks, then check validation trajectories, return and action distributions.
- [ ] Run remaining lambda settings and three seeds as feasible; save preprocessing + policy checkpoints.
- [ ] Compare with baseline validation frontier and diagnose overfitting.

Gate: trained policy reloads, respects masks and reproduces saved validation results. PPO does not have to win. If behind schedule, skip Phase 6.

### Phase 6 — Optional robustness studies (days 21–23) | Local + GPU

- [ ] Retrain ablations on train and compare on validation.
- [ ] Freeze all candidate policies, checkpoints and reporting protocol.
- [ ] If possible run frozen shift and fresh-inference tests; disclose limitations.

Gate: optional runs documented as completed or explicitly skipped; no post-test tuning.

### Phase 7 — Final evaluation and release (days 24–28) | Local CPU

- [ ] Freeze evaluation manifest before opening held-out scores; run the preselected test set for all locked methods and seeds.
- [ ] Save episode results, confidence intervals, accuracy–cost frontier, cost saving, action breakdown and failure cases. Explicitly answer the research question with comparisons against the strongest one-step and sequential non-RL baselines, including negative or statistically inconclusive findings.
- [ ] Implement a replay CLI accepting cached question ID, method and lambda; display answer, actions and compute proxy. Clearly reject arbitrary uncached input or label any actual live inference.
- [ ] Write concise README (problem, architecture, setup, reproduce, use, results, limitations), results report and reproduce from clean setup.

Gate: tests pass, results regenerate from documented commands, CLI works, all claims use measured values. Leave a day for fixing reproducibility issues.

### Phase 8 — Cache-aware inference routing (days 29–34) | Local CPU + free GPU for new LLM outputs

**Prerequisite:** Phase 7 core evaluation is complete. Keep the original GSM8K experiment, scores, action definitions and checkpoints unchanged. Evaluate the extension on a separate request workload. Goal: find out whether cache-aware RL reduces inference effort beyond exact caching, fixed similarity rules and simpler learned cache gates without unacceptable accuracy loss.

#### 8.1 Architecture and scope

```mermaid
flowchart TD
    Q[Incoming request] --> X[Exact response lookup]
    X -->|Compatible hit| A[Return cached response]
    X -->|Miss| S[Semantic lookup]
    S --> P[Cache-aware policy]
    P -->|USE_CACHE| A
    P -->|CALL_SMALL or CALL_LARGE| E[Existing inference and verification flow]
    E --> F[Return selected answer]
    F --> C[Eligible response cache insertion in optional live demo]
```

- Exact caching: Python dictionary keyed by the original request plus relevant context, prompt/config, model policy version and knowledge/data version. Do not lowercase or remove meaningful numbers or punctuation. Only bypass the policy on a compatible hit.
- Semantic caching: one small frozen Sentence Transformers encoder (e.g. all-MiniLM-L6-v2, check license/revision), normalized vectors and NumPy cosine similarity. Retrieve the highest-scoring eligible candidate. Do not use a vector database for the MVP.
- Treat similarity as evidence, not correctness. Requests with different numbers, entities, dates, negations or permissions may need different answers. Restrict MVP to public, stable, standalone questions; exclude personalized, changing or sensitive data.
- Keep generation cache (offline replay lookup) and response cache (answer reuse) in distinct modules. Store response text, source request, compatible config, source model, embedding and provenance. SQLite persistence is optional; an in-memory dictionary plus arrays is sufficient.
- Core checkpoints have different observation/action shapes; train a separate cache-aware policy rather than silently loading an incompatible policy.

#### 8.2 Benchmark and evaluation integrity

Build a small reproducible closed-domain FAQ/short-answer dataset with unambiguous reference answers. Use stable public facts or a small self-contained synthetic reference corpus; if a reference passage is used, provide the same context to every LLM and method. Prefer constrained short answers and a documented normalization/aliases scorer, with manual review of ambiguous cases.

Initial target: 100–150 independent intent/fact groups, each with 4–6 evaluated requests, including exact repeats, paraphrases, novel misses and difficult near-matches that require different answers. Pilot on a few training groups first; scale according to GPU quota and report actual sample counts. Include deliberately wrong model-generated cache entries naturally rather than replacing generated answers with gold answers.

- Split by underlying intent/fact family, including confusing neighboring intents within the same split, into train/validation/test (e.g. 60/20/20, seed 42). Keep the same underlying fact from leaking across partitions. Reserve separate seed/warm-up requests for each split; their actual model-generated answers may populate that split's cache, never the held-out evaluation references. Exact repeats of warm-up queries are intentional within a split.
- Generate warm-up responses using one predeclared frozen model/config. Freeze the response-cache snapshot separately for each split before scoring evaluation queries. Use identical snapshots, request ordering, eligibility criteria and model generation cache across methods. No test labels used to populate, filter or tune the cache.
- Record request type, intent group, expected answer, cache provenance and all model branches needed for replay. Keep these labels evaluator-only. Feature inputs must come from the request and an actually retrieved candidate, never future generations.
- Generate small/large/verify outputs for new requests on free GPU once; reuse validated cached generations during CPU training. If quota is insufficient, reduce benchmark size before scoring or mark extension pending.
- MVP uses a frozen warm cache, so episodes remain independent. Report warm-up cost, cache size and amortized cost separately. For an optional sequential live demo, begin with a declared initial cache and insert only responses generated by earlier requests, without using reference answers; evaluate methods independently on the same chronological trace. Do not use future cache entries or claim the frozen experiment learned long-term cache eviction.

#### 8.3 RL changes

After an exact miss, perform and charge semantic lookup once for methods that use it. Extend the initial legal action set:

| Stage | Legal actions |
|---|---|
| Start, eligible semantic candidate | USE_CACHE, CALL_SMALL, CALL_LARGE |
| Start, no eligible candidate | CALL_SMALL, CALL_LARGE |
| Cache answer selected | STOP |
| Small answer available | STOP, VERIFY, CALL_LARGE (VERIFY only if enabled) |
| Verified answer available | STOP, CALL_LARGE |
| Large answer available | STOP |

An exact compatible hit returns directly, outside the PPO episode; still include it in end-to-end evaluation. USE_CACHE selects the retrieved answer, then terminates via STOP with no LLM call. Mask USE_CACHE when no candidate exists. Keep the original model actions and correctness reward.

Additional observations: cache-candidate flag, cosine score, optional simple lexical overlap and number/entity mismatch flags, lookup cost. Mask unavailable fields. Start with flags and similarity only; add features only if pilot evidence supports them. No gold answer, cached-answer correctness, intent label or hidden model output reaches the policy.

```
total_cost = lookup_cost + embedding_cost + paid_LLM_call_cost
episode_return = correct - lambda * total_cost
```

Reuse the core LLM compute-proxy definition and frozen normalization for comparability of units. For embedding compute use the same parameter-token proxy with encoder tokens, normalized by the existing large-call denominator; record indexing/lookup CPU time separately and do not add milliseconds to a compute proxy. Include embedding cost even when no candidate is found or the cache is rejected. Exact lookup still has overhead; report latency, and account for lookup in the reward only if converted using an explicitly documented calibrated common proxy (otherwise set lookup proxy to zero and state its exclusion). Report warm-up embedding and LLM generation costs and amortization assumptions; don't claim a free embedding lookup or precise FLOPs. Real wall-clock end-to-end latency requires actual live model calls under comparable hardware/workload, not replay duration.

Train a separate CPU MaskablePPO model using the same simple architecture, seeds and validation checkpoint protocol. Start with the locked primary lambda; a small candidate grid is optional. Do not change the core evaluation retrospectively.

#### 8.4 Baselines and metrics

| Method | Behavior |
|---|---|
| No response cache | Existing strongest router/cascade on the new-task training split, with no cache lookups |
| Exact only | Compatible exact hit otherwise same fallback router |
| Exact + semantic threshold | Exact hit otherwise reuse if validation-tuned similarity passes threshold; same fallback |
| Exact + supervised cache gate | Logistic regression predicting candidate correctness from observable features; choose cache or fallback by validation-tuned expected utility |
| Exact + cache-aware PPO | Same exact lookup; PPO may reuse semantic candidate or run model flow |

Use the same eligible candidates, scoring, fallback model options and cache snapshot. Give the threshold and supervised gates access to the same permitted mismatch guards/features when appropriate. Compare against the strongest baseline, not just always-large or no-cache.

Record overall accuracy; exact and semantic hit/reuse rates; wrong cached answers / reused answers (report N/A if no reuse); wrong cached answers / all requests; accuracy by request type; LLM calls avoided; normalized compute cost and saving; warm-up amortization; lookup/embedding time; action frequencies and failure examples. For optional live runs report comparable p50/p95 end-to-end latency. Report cluster-paired bootstrap confidence intervals by intent family, because paraphrases and repeats are correlated; include variation across PPO seeds.

Set the acceptable accuracy loss and false-reuse target before test evaluation (initial targets: ≤2 percentage points loss versus no-cache, ≤2% wrong reused answers; pilot may justify revisions). A useful cache should save mean compute including lookup/embedding overhead while meeting these targets. Claim RL adds value only if it improves the strongest simple/learned cache gate at comparable cost/accuracy or preselected utility, with uncertainty supporting the claim. If a threshold wins, report that honestly. Do not treat these targets as promised results.

#### 8.5 Implementation checklist

- [ ] Day 29: create FAQ benchmark, locked grouped splits/warm-up manifests, scoring tests and request categories.
- [ ] Day 30: implement exact/semantic response cache, context compatibility and simple lookup tests; do tiny CPU embedding and GPU generation smoke runs.
- [ ] Day 31: generate required model outputs in resumable shards; prepare frozen response snapshots; add cache observations/actions and reward accounting tests.
- [ ] Day 32–33: implement no-cache/exact/threshold/supervised baselines, train PPO on CPU and tune on validation only; lock settings.
- [ ] Day 34: evaluate held-out workload, document accuracy–cost curves, false hits, limitations, tests and reproducibility; add replay CLI option showing the cache decision and whether a model call was avoided.

Gate: cache behavior is correct on exact matches, paraphrases, hard negatives and misses; no cross-context or future-data reuse; reward/cost accounting and action masks tested; independent evaluation is reproducible and reports cache quality and costs (even if RL fails to beat simpler baselines). Update README and reports/cache_results.md with measured results only. Skip or defer the extension if GPU quota or core milestones are not met.

## 10. Risks and priorities

| Risk | Mitigation |
|---|---|
| GPU quota / model too slow | Pilot estimate, resumable shards, reduced predefined scale; freeze any quantization change after repilot |
| Verification is weak | Remove VERIFY consistently and report why |
| PPO fails to outperform | Report honestly; explain shallow decision tree and stronger supervised baselines |
| Small datasets / contamination | Held-out questions, multiple seeds, paired intervals; GSM8K pretraining overlap may exist |
| Leakage or incompatible caches | Separate references, test observation invariance, enforce manifests |
| Semantic cache false hits | Context-scoped keys, hard negatives, validation-tuned acceptance, fallback to LLM; report false reuse |
| Cache experiment leakage | Independent intent groups and frozen warm-up snapshot; no future requests or test-label-based cache selection |
| Scope creep | Complete Phase 7 before Phase 8; complete core evaluation and CLI before UI, extra models or deployment |

## 11. Project completion and progress

Deliverables: locked configs/splits and resumable generation notebook; validated cache; environment and tests; strong baselines; trained policies; reproducible evaluation report/plots; CLI and README.

2026-12-30 | Phase 0 technical checks passed on Conda Python 3.11.18. Pinned torch==2.15.0+cpu in requirements.txt after Windows blocked 2.16.0. README.md import and CPU tensor check passed with MaskablePPO. python -m pip check clean. python -m pytest -q passed both FrozenLake cases in tests/test_setup.py. Learner walkthrough deferred until project completion.

2026-12-31 | Phase 1 in progress. `python -m pytest -q` passed 19 tests. A synthetic run in mlenv exercised 600 records, eight Parquet shards, the pilot report and 30-case review export, and rejected a missing shard. Local package installation and GSM8K download were blocked by DNS. Colab run returned as data/gsm8k_pilot_results.zip and extracted into data/pilot.

2026-12-31 | Verified split isolation, 600 checkpoints against eight shards, six outputs for the first two questions and the answer endings for all 30 review cases. Reproduced results.json exactly with inferpilot.pilot.report on an isolated copy. Original small/verify/large scores 0%/1%/57%, parse failures 196/196/80, truncations 109/98/76. AUROC undefined. Original oracle cost ratio 0.590 and projected 29.59 GPU hours for 3,619 questions are provisional. Among non-truncated parse failures, 55 small outputs had a single numeric boxed value matching the reference. Revisit parsing and truncation before selecting models or VERIFY. Preserve original results.

2026-12-31 | Pilot rescoring. `python -m pytest -q` passed 34 tests. Ran `python -m inferpilot.pilot` with mlenv. Reproduced data/pilot_rescored/results.json, checked 30 review cases and verified all 600 original calls unchanged. Accuracy on all 200 questions: small 35.5%, verification sample 35.5%, large 59.5%. Gap 24 pp. Mean relative costs 0.168, 0.164, 1.0. Hindsight oracle reached large accuracy at 35.0% of its cost, maximum accuracy 63%. Five-fold small-error AUROC 0.940 before verification, 0.964 with agreement. Exploratory check restricted to the 93 parseable small answers: 0.803 and 0.851. These diagnostics do not establish a benefit after charging verification cost. Estimated 29.59 GPU hours for 3,619 questions. 283 of 600 hit the cap; 277 had no complete answer. Three further outputs ended with empty placeholders. Hold the model and VERIFY decision until checking a shorter prompt on pilot data and assessing quota. Regenerate the entire pilot separately if changing generation settings. Do not mix runs.

2026-12-31 | Prepared artifacts/prompt_comparison.ipynb for manual Colab execution. Compare short equations with the original prompt on the first 25 locked pilot IDs. Same model revisions, seed, decoding and token cap. Original small/verify/large correct counts 9/9/15, truncations 13/10/9 and 592.05 generation seconds. Review accuracy alongside missing answers, truncations, compute and projected GPU hours. This is a screening run only. 35 local tests passed. A synthetic second arm verified reporting and rejection of a changed cap. Comparison completed below.

2026-12-31 | Checked data/prompt_comparison.json against the original 25 pilot IDs and recomputed both time estimates. Original to concise correct counts (out of 25) were 9 to 5 small, 9 to 2 verification and 15 to 7 large. Across 75 calls, truncations fell from 32 to 8, missing answers from 31 to 27 and generation time from 592.05 to 181.29 seconds. Do not expand the concise prompt to 200. Keep the original as baseline. Only summary metrics returned for the concise run. Inspect the saved outputs before attributing errors or spending more GPU time.

2026-12-31 | Verified data/concise_pilot.parquet against all 75 expected keys, the comparison config ID and both score and timing summaries. See reports/pilot.md. Keep the original prompt and Qwen pair with optional VERIFY. No new generation. The first two questions are present but the separate GPU smoke execution was not independently observed. Remaining free GPU capacity is unknown. No Phase 2 work started.

2026-12-31 | Phase 1 review. 35 tests passed via python -m pytest -q in inferpilot. Rescored an isolated copy of the original archive in mlenv. Matched the full results, all 600 calls, 30 review cases and both prompt summaries. Verified split sizes and normalized separation. Validated notebook structure and Python syntax only. No GPU execution during review. See section 9 for remaining issues.

2026-12-31 | Phase 1 cleanup. 46 tests passed with python -m pytest -q. Replayed the original ZIP in a temporary folder using mlenv. All 600 pilot metrics and the 25-question baseline reproduced, and all 675 parsed answers were unchanged. Validated notebook structure and cached smoke resume. Tiny random CPU model in novaloop matched serial tokens, lengths and log probabilities at batch size 4, with repeatable verification sampling. This used Transformers 5.12.1, not the GPU environment. PyPI DNS failure prevented installing pyarrow, scikit-learn and datasets in inferpilot. No new GPU run, quota confirmation or speedup claim.

2027-01-01 | Verified data/batch_summary.json configuration hash, original model revisions, prompt, split hash and first 25 IDs. T4 greedy batch 4, verification batch 1. Generation took 332.85 vs 592.05 seconds (1.78x throughput). Both runs had 9/9/15 correct, 12/10/9 missing and 13/10/9 truncated across small/verify/large. Aggregate equality does not establish identical responses. Projected 17.4 hours for 3,619 questions, subject to quota. Only the first 25 batched questions can be reused in this configuration. Full 200-question batched validation pending. PyArrow 24, datasets and sklearn imported in inferpilot, 200 pilot questions loaded and pip check passed.

2027-01-01 | Verified data/gsm8k_batched_results.zip in data/pilot_batched. Smoke record, locked IDs, 600 checkpoints, eight shards, 25-question summary and 90 review rows matched. Recomputed metrics matched except for rounding below 1e-9 seconds. Use batch size 4 for greedy calls and 1 for VERIFY, without mixing serial data. Estimated 15.89 remaining T4 hours at target scale with compatible reuse. Free quota unconfirmed.

Phase 8 is planned, not started. Update the relevant task checkboxes only after verifying actual evidence. For each completed phase add one short entry here: date, phase, tests/commands and result, artifact paths, unresolved blockers. Don't claim completion when a GPU run or gate is pending.

Optional Phase 8 deliverables: response-cache module, independent request benchmark, cache-aware policy and baseline comparison, tests, separate cache report and replay/optional live demo.

Resume/interview: describe sequential routing, replay RL, masking, reward design, leakage prevention, accuracy–cost evaluation and baselines. If Phase 8 is completed, also explain response caching, exact vs semantic cache hits, false-hit detection and cache-aware cost trade-offs. Add quantitative resume bullets only after measuring results.

## 12. Reference starting points

- RouteLLM: https://arxiv.org/abs/2406.18665
- FrugalGPT: https://arxiv.org/abs/2305.05176
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- Model cards: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct and https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- Hugging Face Deep RL course: https://huggingface.co/learn/deep-rl-course
- Gymnasium: https://gymnasium.farama.org/
- sb3-contrib MaskablePPO: https://sb3-contrib.readthedocs.io/

Use AGENTS.md for coding rules. References from the supplied plan are starting points, not newly verified documentation.
