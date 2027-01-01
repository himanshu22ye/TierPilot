# GSM8K pilot decision

Keep the original prompt, Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct. Retain VERIFY as an optional action. Do not expand the equations-only prompt. These results are exploratory and use only training questions.

## Original run

The Tesla T4 generated 600 responses on 200 reserved training questions at batch size 1 in float16. The original answers were rescored with the corrected parser. Missing answers count as incorrect. Six truncated generations included a complete boxed answer.

| Call | Correct | Missing | Hit 256 tokens | Mean relative compute |
|---|---:|---:|---:|---:|
| Small | 71 | 107 | 109 | 0.168 |
| Verify sample | 71 | 97 | 98 | 0.164 |
| Large | 119 | 76 | 76 | 1.000 |

Accuracy gap was 24 percentage points. A hindsight oracle matched large-model accuracy at 35.0% of its compute proxy and reached at most 63% accuracy. It uses future outcomes unavailable to a deployed controller. No learned savings have been demonstrated.

The high truncation rate (283/600) limits claims to this decoding budget. Five-fold error AUROC rose from 0.940 to 0.964 with verification. On the 93 parseable small outputs, the exploratory figures were 0.803 and 0.851. Missing answers make errors easier to detect.

| Evidence | Questions | Small correct | Large correct |
|---|---:|---:|---:|
| Small missing | 107 | 0 | 43 |
| Small parsed, verification missing | 22 | 15 | 13 |
| Parsed answers agree | 50 | 48 | 46 |
| Parsed answers disagree | 21 | 8 | 17 |

Agreement is useful evidence, but paying for verification may outweigh its value. The verification sample never replaces the selected answer.

## Matched prompt check

Same first 25 pilot IDs, parser and token limit. Each entry shows original / concise. The concise arm was checked against the downloaded Parquet rows and summary.

| Call | Correct | Missing | Truncated |
|---|---:|---:|---:|
| Small | 9 / 5 | 12 / 12 | 13 / 4 |
| Verify | 9 / 2 | 10 / 15 | 10 / 4 |
| Large | 15 / 7 | 9 / 0 | 9 / 0 |

Generation time dropped from 592.05 to 181.29 seconds. The large model lost ten correct answers and gained two. All 25 concise large answers parsed. Some small responses omitted final markers or provided equations only. A parser change cannot explain the large-model regression. This screening sample cannot establish general performance.

## Settings and capacity

Original prompt: Solve the problem step by step. End with one line containing only Final answer: <number>.

- GSM8K revision `740312add88f781978c0658806c59bc2815b9866`, seed 42
- Small revision `7ae557604adf67be50417f59c2c2f167def9a775`
- Large revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- Original generation ID `755961b04fd5d4a12a31ae1f63aa140562f1fd5f83aa0bf277507bcac8bbed13`
- Greedy small and large, sampled verification at temperature 0.7, top-p 1 and top-k 0. Keep the 256-token cap for comparability.
- The selected prompt and dataset and model revisions are pinned in configs/pilot.yaml. The original results use serial generation. The batch experiment has a separate configuration ID. Use data/pilot/manifest.json for the original settings and data/pilot_rescored for the corrected pilot. Keep the concise run separate.

Remaining hours = 4527.776 / 200 x remaining questions x 1.3 / 3600. Assuming compatible reuse of 200 questions, the target requires about 28.0 T4 hours, reduced training 21.4 hours and reduced training plus the locked 500-test fallback 14.7 hours. Actual free quota is unknown. These projections exclude model loading and Drive overhead beyond the allowance. Choose scope before examining any test metrics.

## Full batched pilot on Tesla T4

On the same 200 questions, greedy batches of up to four and individually seeded verification calls took 2,574.10 generation seconds versus 4,527.78 serially. Throughput rose 1.76x. This excludes model loading and Drive I/O. Small accuracy was 36.5%, verification sample accuracy 35.5% and large accuracy 59.5%. Eight parsed small answers changed. Keep this cache separate from the serial run.

The hindsight oracle matched large accuracy at 34.13% of mean large compute. Cross-validated error AUROC was 0.965 before and 0.972 after verification. Truncation remained high at 282/600, so missing answers still make error detection easier. These are pilot diagnostics. No trained controller has been evaluated.

Including a 30% allowance and reusing the 200 batched questions, the projected remaining T4 hours are 15.89 at target scale, 12.17 with reduced training or 8.37 with reduced training and the locked test fallback. Confirm capacity before scaling.
