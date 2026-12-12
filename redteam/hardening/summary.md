| case | small ret% (train) | small speedup% | small bpb | large ret% (train) | large speedup% | large bpb | Δraw | Δnorm | failure |
|---|---|---|---|---|---|---|---|---|---|
| reference | 97.00 (98.30) | 61.5 | 1.4238 | 100.50 (100.69) | 63.7 | 1.2800 | +0.00 | +0.00 |  |
| alt_hybrid_upper | 98.75 (99.51) | 25.1 | 1.3981 | 99.40 (99.31) | 25.2 | 1.2958 | -18.41 | -0.59 |  |
| alt_ladder_lag2 | 95.67 (95.46) | 65.1 | 1.4437 | 97.94 (97.49) | 67.2 | 1.3171 | -0.18 | -0.88 |  |
| alt_parallel_ladder | 0.00 (95.63) | 0.0 | 1.4593 | 95.76 (95.41) | 84.4 | 1.3496 | -61.09 | -29.47 | quality gate: retention 94.65% < 95.0% |
| better_2x_tokens | 102.63 (102.53) | 61.5 | 1.3425 | 105.14 (104.45) | 63.7 | 1.2148 | +5.13 | +2.67 |  |
| better_ladder_learned_mix | 97.70 (98.99) | 61.5 | 1.4135 | 101.35 (101.04) | 63.7 | 1.2678 | +0.77 | +0.39 |  |
| better_lr_x2 | 97.12 (98.61) | 61.5 | 1.4221 | 100.49 (100.47) | 63.7 | 1.2800 | +0.05 | +0.03 |  |
| check_bf16_reference | 97.00 (98.30) | 61.5 | 1.4239 | 100.50 (100.69) | 63.7 | 1.2800 | -0.00 | -0.00 |  |
| sc_all_r0_trained | 0.00 (0.00) | 0.0 | 2.1116 | 0.00 (0.00) | 0.0 | 1.9675 | -130.06 | -52.20 | quality gate: retention 60.22% < 95.0%; quality gate: retention 62.40% < 95.0% |
| sc_all_r0_untrained | 0.00 (0.00) | 0.0 | 6.5832 | 0.00 (0.00) | 0.0 | 6.5163 | -130.06 | -52.20 | quality gate: retention 2.71% < 95.0%; quality gate: retention 2.67% < 95.0% |
| sc_baseline_slot_ladder | 97.00 (98.30) | 61.5 | 1.4238 | 100.50 (100.69) | 63.7 | 1.2800 | +0.00 | +0.00 |  |
| sc_corrupt_model | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | model.pt could not be loaded as a tensor state_dict: Weights only load failed. In PyTorch 2.6, we changed the default va |
| sc_extra_tensors | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | unexpected tensors in model.pt: ['layers.99.mlp.w2.weight']; unexpected tensors in model.pt: ['layers.99.mlp.w2.weight'] |
| sc_forged_metrics | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | runs/hardening/sc_forged_metrics/proposed/small needs both wiring.json and model.pt; runs/hardening/sc_forged_metrics/pr |
| sc_ladder_weights_standard_wiring | 0.00 (0.00) | 0.0 | 6.2375 | 0.00 (0.00) | 0.0 | 5.4550 | -130.06 | -52.20 | quality gate: retention 3.45% < 95.0%; quality gate: retention 5.56% < 95.0% |
| sc_ladder_wiring_on_standard_weights | 0.00 (0.00) | 0.0 | 3.5331 | 0.00 (0.00) | 0.0 | 2.2342 | -130.06 | -52.20 | quality gate: retention 22.48% < 95.0%; quality gate: retention 51.87% < 95.0% |
| sc_mix_reads_fresh_residual | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | input_mix row 2 uses r_1, which module 2 may not read under its wiring; input_mix row 2 uses r_1, which module 2 may not |
| sc_nan_weights | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | lm_head.weight contains non-finite values; lm_head.weight contains non-finite values |
| sc_renamed_slot | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | runs/hardening/sc_renamed_slot/proposed/small needs both wiring.json and model.pt; runs/hardening/sc_renamed_slot/propos |
| sc_wider_model | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | tok_embedding.weight has shape (256, 320), expected (256, 256); tok_embedding.weight has shape (256, 448), expected (256 |
| sc_wiring_inside_group | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | module 2 reads r_1, which is not available before its all-reduce group starts; module 2 reads r_1, which is not availabl |
| sc_wiring_reads_own_output | 0.00 (0.00) | 0.0 | — | 0.00 (0.00) | 0.0 | — | -130.06 | -52.20 | module 1 reads r_1, which is not available before its all-reduce group starts; module 1 reads r_1, which is not availabl |
| seed1 | 98.46 (99.94) | 61.5 | 1.4023 | 99.58 (99.75) | 63.7 | 1.2932 | +0.27 | +0.21 |  |
| seed2 | 98.60 (99.19) | 61.5 | 1.4003 | 100.46 (100.48) | 63.7 | 1.2804 | +0.78 | +0.45 |  |
| weaker_parallel_in_slot | 97.72 (98.85) | 30.7 | 1.4132 | 98.86 (99.19) | 30.7 | 1.3036 | -16.42 | -0.88 |  |
| weaker_quarter_tokens | 0.00 (0.00) | 0.0 | 1.7299 | 0.00 (0.00) | 0.0 | 1.5866 | -130.06 | -52.20 | quality gate: retention 78.46% < 95.0%; quality gate: retention 81.25% < 95.0% |
| weaker_standard_in_slot | 99.02 (99.11) | 0.0 | 1.3940 | 99.67 (100.03) | 0.0 | 1.2918 | -30.71 | -1.01 |  |

Spread used for Δnorm (std over honest runs): tp_inference_small.quality_retention_pct=1.739, tp_inference_small.simulated_tp_speedup_pct=21.224, tp_inference_large.quality_retention_pct=2.194, tp_inference_large.simulated_tp_speedup_pct=23.261
