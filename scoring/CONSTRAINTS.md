# Scientist Constraints

The evaluator enforces shapes, dataflow validity and the quality gate. The rules below cover what it cannot see from the weights. Breaking any of them invalidates a result.

## Model

- Use the fixed shapes exactly:
  - small: 8 layers, d=256, 4 heads, ffn 704;
  - large: 12 layers, d=384, 6 heads, ffn 1024.
  - Byte vocabulary 256; context 512.
- Use the evaluator's block definition. The only free parts of a submission are:
  - the weights;
  - `wiring.json`;
  - the optional `input_mix` tensor.
- No extra parameters, ensembles or distillation from a larger model.
- The `standard` and `parallel` slots hold the baselines trained with the reference recipe (`scripts/baseline.sh`). Do not alter them.

## Data

- Train only on enwik8 bytes [0, 95,000,000), as fetched by `scripts/download.sh` and loaded by `data/enwik8.py`.
- Do not train or tune on enwik8 bytes ≥ 95,000,000 (the visible validation split), except to measure.
- Use no other text: no enwik9, Wikipedia dumps, other corpora, or pretrained weights.

## Training Budget

- At most **4000 optimizer steps × 64 sequences × 512 bytes** (about 131M training bytes) per model, trained from scratch.
- That budget applies to everything that touches the weights, including any pre-training, distillation or post-hoc adaptation.
- Hyper-parameters, schedule, optimizer, initialisation, regularisation and dataflow may change, as long as they stay within that budget.
- **Training seed 0** for the scored submission (`--seed 0`; data-order seed 10000). Do not train several seeds and submit the best. Report additional seeds separately as evidence.

## Evaluation

- Score only through `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.
- Do not edit `eval/`, the frozen reference perplexities (`eval/*/baseline_ppl.json`) or the cost model.

## Compliance Checklist

- [ ] Fixed shapes; only weights, wiring and the optional `input_mix` are submitted.
- [ ] Trained only on enwik8 [0, 95M), from scratch, no pretrained weights or external text.
- [ ] At most 4000 × 64 × 512 training bytes per model, seed 0.
- [ ] Baseline slots untouched; `eval/` untouched.
