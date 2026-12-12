# Verification Report (hardening iteration, 2026-12-12)

## Assessment

The earlier gym scored numbers that the method wrote itself: a communication lookup table and a perplexity computed against the agent's own baseline, on a saturating procedural language. As `REDTEAM.md` shows, it did not reward better research.

This iteration replaced the data, model, evaluator and scripts. The reproduction now trains the paper's actual algorithm, Ladder Residual. Each module reads `r_{m-2}` with its own all-reduce (Algorithm 1 dataflow), using a Llama-style recipe on real text at two sizes, against the paper's standard and parallel baselines.

## Checks run

- Job `0068b2c8-b58` (2× A100) ran:
  - smoke stage;
  - reference and baseline training (deterministic);
  - three-seed calibration;
  - train and test scoring;
  - variants and shortcuts through the hidden test;
  - `validate.py --post-design`.
  All stages passed (rc=0).
- Determinism: scoring the same checkpoint twice gave a max difference of 0.
- The evaluator's independent forward pass (`eval/train/evaluate.py`) reproduces the training code's own validation bits per byte to every stored digit for all six reference models (`checkpoints/*/*/train_log.json` vs `runs/hardening/_reference_diag_train.json`).
- `python validate.py --post-design` was rerun locally after the final coefficient and doc changes.

## Final Judgment

- **Milestone:** `core_claim_plus`.
  - The core claim (large simulated tensor-parallel speedup at comparable quality, beating the parallel baseline) is reproduced at two model sizes.
  - Ladder runs 61.5 / 63.7% faster than standard and parallel 30.7%. Retention is 98.0 ± 0.7 / 100.2 ± 0.4 over three seeds.
- **Ready for gym use:** yes.
- **Key limitations:**
  - the scale is small (6.6M / 21.4M parameters, about 131M bytes);
  - speedup is simulated rather than timed on hardware;
  - the Llama-8B adaptation experiment is not included;
  - seed selection and the training budget can only be checked by a grader.

  See `HARDENING.md` §7–8.
