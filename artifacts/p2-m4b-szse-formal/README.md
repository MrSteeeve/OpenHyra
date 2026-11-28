# P2-M4b SZSE Level-2 Dual-Model (GPT vs. DeepSeek) Isomorphic Z -> X -> dY Control & Unseen Zero-Residual Prior Exam (2026-11-29)

This sealed bundle contains the complete preregistered receipts, API call ledgers, candidate Python architectures, 20-day independent SZSE holdout evaluations, and Loop 2 cross-stock counterfactual transplant results for `P2-M4b`, built on the locked `4 + 6 + 1 = 11`-stock SZSE Level-2 stratification from `p2-m4a-szse-stratification/locked_m4_manifest.json` (`13e20a3337eb...`).

## Quota, Anonymization, and Isolation Guarantees

1. **Dual-model hard quota (`148/148` formal calls + `2/2` preflight handshakes)**:
   - `gpt-6.2-sol`: `1` preflight handshake (`PASS`) + `60` exploration calls (`4` stocks × `3` arms × `5` rounds) + `14` unseen zero-residual single-shot calls (`7` stocks × `2` arms × `1` shot) = `74/74` formal calls.
   - `deepseek-flash`: `1` preflight handshake (`PASS`) + `60` exploration calls + `14` unseen zero-residual single-shot calls = `74/74` formal calls.
   - Loop 2 real-market cross-stock single-factor transplants (`szse_memory`: `002024.SZ <-> 000725.SZ`; `szse_thinness`: `002024.SZ <-> 000661.SZ` across `19` shared calendar holdout dates): `0` API calls.
2. **Strict stock anonymization**: all `148` outbound prompts use anonymous environment identifiers (`szse_exp_01..04`, `szse_unseen_01..06`, `szse_unseen_ctrl`) and pass `assert_zero_identity_leak` (zero stock tickers, Chinese company names, RMB prices, or calendar dates).
3. **No binary market slices or PyTorch checkpoints in Git**: `.npz` market slices and `.pt` checkpoints reside exclusively in the external local work directory; all six prior `artifacts/p2-*` sealed directories remain untouched.

## Baseline commits

- Stochopia [`569b4226387ad2eb0ef3be679fe6b33c153c3ca6`](https://github.com/MrSteeeve/Stochopia/commit/569b4226387ad2eb0ef3be679fe6b33c153c3ca6)
- OpenHyra [`d4e70398e4bb985528bd8d48b75f1445587fdef0`](https://github.com/MrSteeeve/OpenHyra/commit/d4e70398e4bb985528bd8d48b75f1445587fdef0)

| Path | Evidence |
| --- | --- |
| `registration.json` | Preregistered dual-model configuration, `74 + 74 = 148` call caps, anonymous ID bijections, and disjoint prior-card alignment rules |
| `handshakes.json` | Preflight connectivity check receipts for `gpt-6.2-sol` and `deepseek-flash` (`2/2 PASS`) |
| `baseline.json` | Shared `B0` (`Flat-GRU`, 60 state scalars) 3-seed `(103, 137, 211)` fit and 12-day `K = 4` dev evaluation across all 11 locked stocks |
| `initial_control_audit.json` | Pre-API zero-identity-leakage and non-`Z` prompt isomorphism audit across all 24 exploration tracks and 28 unseen zero-residual slots |
| `api_calls_gpt-6.2-sol.jsonl` | Durable reservation and completion receipts for all `74` formal `gpt-6.2-sol` HTTP calls |
| `api_calls_deepseek-flash.jsonl` | Durable reservation and completion receipts for all `74` formal `deepseek-flash` HTTP calls |
| `trajectories/` | Complete 5-round `FoldingLedger` records and preregistered request/prediction receipts for all 24 exploration trajectories |
| `zero_residual/` | Single-shot request, structured prediction, and gate receipts for all 28 unseen zero-residual prior-exam slots |
| `candidates/` | Complete Python source files for `B0.py` and every valid/gate-passed candidate architecture |
| `freeze.json` | Global pre-holdout seal locking all 24 trajectory winners and approved candidate `SHA256` digests |
| `holdout_receipts/` & `holdout.json` | Per-stock 20-day `holdout_test` authorization receipts and `K = 4`, 2,000-draw paired bootstrap evaluations |
| `study_summary.json` | Aggregated Exploration and Unseen Prior Exam (`N = 6` clean stocks + `300001.SZ` low-`Q_rec` control) statistics |
| `szse-transplant-freeze.json` & `transplants/` | Zero-API Loop 2 SZSE single-factor counterfactual transplant roster and 19-shared-day contrast receipts |

Run `shasum -a 256 -c SHA256SUMS` in this directory to verify every sealed file. Regenerate the six-table formal report without API calls or model fitting via:

```bash
python -m experiments.szse_m4b_report artifacts/p2-m4b-szse-formal /tmp/p2-m4-formal-report.md
```
