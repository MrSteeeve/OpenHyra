# P2-M4b.1 · Law Surface & Calibrated SZSE Evidence Bundle

Sealed public evidence bundle for `P2-M4b.1` (`Task 0 → Task 0b → Task 1 → Task 2`):

- `m4b_forensics.json` & `m4b_timeout_forensics.json`: `Task 0b` mandatory pre-API gate (`0` API calls) — exact root-cause classification of DeepSeek's `41` `M4b` `GATE_REJECTED` + `19` `PROMPT_CAPACITY_REJECTED` proposals and independent `900s` (`2 × 4` concurrency, `threads=1`) replay of all `15` `M4b` GPT `seed=103 > 180s` timeout candidates (`15/15` converged `VALID`).
- `thinness_dose_response.json` & `dose_response_models/`: `Task 1` (`0` API calls) — 4-level strictly monotonic thinness dose-response surface (`L0_thick..L3_ultra_thin`, fresh seeds `2026_041` / `2026_042`, `16` train + `16` test days, `K=4`) and direct-parent `2 × 2` orthogonal operator ablation (`M00=B0`, `M10=B0+Op_A [cc41b2b628]`, `M01=B0+Op_B [ee83f3ff22]`, `M11=B0+Op_A+Op_B`, plus `b182263955` & `3187201943`).
- `registration.json`, `handshakes.json`, `initial_control_audit.json`, `baseline.json`: `Task 2` pre-registration, dual-model connectivity handshakes (`1` per model), zero-identity-leakage & non-`Z` isomorphism audit, and 5-column calibrated `11`-stock `B0` baseline.
- `api_calls_gpt-6.2-sol.jsonl`, `api_calls_deepseek-flash.jsonl`, `trajectories/`, `zero_residual/`, `candidates/`, `freeze.json`: symmetric `74 + 74 = 148` formal calls (`60` Exploration + `14` Unseen Zero-Residual Prior Exam per model, zero hidden retries) and sealed pre-holdout roster.
- `holdout_receipts/`, `holdout.json`, `study_summary.json`: one-shot 20-day SZSE holdout evaluation across all `11` locked stocks (`N = 4` trajectory-level alignment, two-tier real generative stability vs. stylized propagator proxy metrics, and primary-card entropy).
- `szse-transplant-freeze.json` & `transplants/`: `Loop 2` (`0` API calls) real-market cross-stock counterfactual transplants (`10` frozen claims across `szse_memory` and `szse_thinness`).
- `SHA256SUMS`: cryptographic SHA-256 manifest covering every file in this bundle (zero `.npz` or `.pt` binaries tracked in Git).
