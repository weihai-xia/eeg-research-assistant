# RAG Error Analysis

Generated: 2026-11-14T16:24:08.809990+00:00

## Summary

- retrieval_cases: 38
- retrieval_failures: 0
- answer_cases: 38
- answer_failures: 4
- false_refusals: 2
- negative_false_accepts: 0
- top10_needed: 1

## Topics with failures

| Topic | Cases | Retrieval failures | Answer failures | Answer failure rate |
|---|---:|---:|---:|---:|
| EEG | 33 | 0 | 0 | 0.0% |
| attention | 3 | 0 | 0 | 0.0% |
| domain_adaptation | 3 | 0 | 0 | 0.0% |
| experiments | 1 | 0 | 0 | 0.0% |
| hyperbolic | 3 | 0 | 0 | 0.0% |
| multimodal | 1 | 0 | 0 | 0.0% |
| other | 22 | 0 | 4 | 18.2% |
| self_supervised | 2 | 0 | 0 | 0.0% |

## Questions needing Top-10

- `new_hyperbolic_multimodal`: first relevant rank 10

## Low-ranked / early non-gold papers

- `ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf`: 11 occurrence(s)
- `eeg-conformer-convolutional-transformer-for-eeg-decoding-and-visualization-W4312597583.pdf`: 9 occurrence(s)
- `latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification-W7135088472.pdf`: 9 occurrence(s)
- `eeg-based-multimodal-learning-via-hyperbolic-mixture-of-curvature-experts-W7154448497.pdf`: 7 occurrence(s)
- `hybra-eeg-hyperbolic-global-local-brain-region-aggregation-for-self-supervised-eeg-representation-le-W7221790723.pdf`: 6 occurrence(s)
- `spatio-temporal-graph-attention-transformer-for-eeg-based-emotion-recognition-using-deap-and-seed-da-W7223187333.pdf`: 6 occurrence(s)
- `EEG_Conformer_Convolutional_Transformer_for_EEG_Decoding_and_Visualization.pdf`: 4 occurrence(s)
- `stanet-a-spatiotemporal-attention-network-for-decoding-auditory-spatial-attention-from-eeg-W4206654584.pdf`: 4 occurrence(s)
- `riemannian-geometry-based-eeg-approaches-a-literature-review-W4401202643.pdf`: 4 occurrence(s)
- `explaining-hyperbolic-neural-networks-via-geometry-aware-relevance-propagation-W7214719430.pdf`: 4 occurrence(s)
- `test-time-adaptation-for-eeg-foundation-models-a-systematic-study-under-real-world-distribution-shif-W7155076949.pdf`: 4 occurrence(s)
- `eisatc-fusion-inception-self-attention-temporal-convolutional-network-fusion-for-motor-imagery-eeg-d-W4393241373.pdf`: 3 occurrence(s)
- `applsci-07-01239-v2.pdf`: 3 occurrence(s)
- `global-adaptive-transformer-for-cross-subject-enhanced-eeg-classification-W4380355219.pdf`: 3 occurrence(s)
- `lightweight-convolution-transformer-for-cross-patient-seizure-detection-in-multi-channel-eeg-signals-W4387579639.pdf`: 2 occurrence(s)
- `domain-adaptation-for-eeg-based-cross-subject-epileptic-seizure-prediction-W4391480775.pdf`: 2 occurrence(s)
- `temporal-spatial-representation-learning-transformer-for-eeg-based-emotion-recognition-W4319996529.pdf`: 2 occurrence(s)
- `damsdan-distribution-aware-multi-source-domain-adaptation-network-for-cross-domain-eeg-based-emotion-W4415964459.pdf`: 1 occurrence(s)
- `eeg-based-emotion-recognition-a-tutorial-and-review-W4220866631.pdf`: 1 occurrence(s)
- `an-enhanced-source-free-unsupervised-domain-adaptation-framework-for-cross-dataset-eeg-emotion-recog-W7166536328.pdf`: 1 occurrence(s)

## Suspected BM25 keywords

These are heuristic indicators from terms in cases with early non-gold results.

- `eeg`: 170
- `hyperbolic`: 59
- `attention`: 45
- `transformer`: 44
- `conformer`: 43
- `adaptation`: 38
- `learning`: 37
- `heegnet`: 30
- `emotion`: 29
- `recognition`: 24
- `cross-subject`: 23
- `domain`: 21
- `geometry`: 21
- `hybra-eeg`: 20
- `latte`: 20
- `type`: 19
- `review`: 18
- `decode`: 17
- `multimodal`: 16
- `mixture-of-curvature`: 16
- `analysis`: 16
- `representation`: 16
- `self-supervised`: 15
- `classification`: 15
- `addressed`: 15
- `network`: 15
- `global`: 15
- `components`: 14
- `combine`: 14
- `model`: 14

## Failed answers / possible false refusals

- `hyperbolic_hcfsln`
- `compare_hyperbolic_methods`
- `compare_heegnet_moce_hyperbolic`
- `compare_latte_conformer_attention`

## Interpretation

BM25 suspects are diagnostic signals, not proof that a single keyword caused an error. Inspect the corresponding top_results and rerun retrieval after changing weights or chunking.
