# RAG Error Analysis

Generated: 2026-11-10T14:32:12.514842+00:00

## Summary

- retrieval_cases: 100
- retrieval_failures: 21
- answer_cases: 33
- answer_failures: 2
- false_refusals: 2
- negative_false_accepts: 0
- top10_needed: 7

## Topics with failures

| Topic | Cases | Retrieval failures | Answer failures | Answer failure rate |
|---|---:|---:|---:|---:|
| EEG Conformer / attention | 4 | 0 | 1 | 25.0% |
| EEG attention / multimodal learning | 1 | 0 | 0 | 0.0% |
| EEG emotion recognition | 1 | 0 | 0 | 0.0% |
| HEEGNet / domain alignment | 3 | 0 | 0 | 0.0% |
| Riemannian EEG | 1 | 0 | 0 | 0.0% |
| domain adaptation / normalization | 1 | 0 | 0 | 0.0% |
| foundation models / test-time adaptation | 1 | 0 | 0 | 0.0% |
| hyperbolic multimodal EEG | 1 | 0 | 0 | 0.0% |
| hyperbolic representation learning | 1 | 0 | 0 | 0.0% |
| other | 84 | 21 | 1 | 1.2% |
| seizure domain adaptation | 1 | 0 | 0 | 0.0% |
| source-free test-time adaptation | 1 | 0 | 0 | 0.0% |

## Questions needing Top-10

- `new_hyperbolic_multimodal`: first relevant rank 10
- `multihop_heegnet_tta`: first relevant rank 8
- `hyperbolic_geometry_busemann`: first relevant rank 9
- `numeric_conformer_attention_min_drop`: first relevant rank 7
- `multihop_selfsupervised_attention`: first relevant rank 7
- `compare_table_emotion_datasets`: first relevant rank 7
- `compare_numeric_latte_hybra`: first relevant rank 9

## Low-ranked / early non-gold papers

- `ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf`: 37 occurrence(s)
- `latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification-W7135088472.pdf`: 26 occurrence(s)
- `eeg-conformer-convolutional-transformer-for-eeg-decoding-and-visualization-W4312597583.pdf`: 24 occurrence(s)
- `eeg-based-multimodal-learning-via-hyperbolic-mixture-of-curvature-experts-W7154448497.pdf`: 17 occurrence(s)
- `hybra-eeg-hyperbolic-global-local-brain-region-aggregation-for-self-supervised-eeg-representation-le-W7221790723.pdf`: 17 occurrence(s)
- `spatio-temporal-graph-attention-transformer-for-eeg-based-emotion-recognition-using-deap-and-seed-da-W7223187333.pdf`: 14 occurrence(s)
- `stanet-a-spatiotemporal-attention-network-for-decoding-auditory-spatial-attention-from-eeg-W4206654584.pdf`: 11 occurrence(s)
- `global-adaptive-transformer-for-cross-subject-enhanced-eeg-classification-W4380355219.pdf`: 10 occurrence(s)
- `EEG_Conformer_Convolutional_Transformer_for_EEG_Decoding_and_Visualization.pdf`: 9 occurrence(s)
- `test-time-adaptation-for-eeg-foundation-models-a-systematic-study-under-real-world-distribution-shif-W7155076949.pdf`: 9 occurrence(s)
- `rectifying-geometric-misalignment-online-source-free-adaptation-for-class-imbalanced-eeg-W7201844957.pdf`: 8 occurrence(s)
- `stgate-spatial-temporal-graph-attention-network-with-a-transformer-encoder-for-eeg-based-emotion-rec-W4365448982.pdf`: 8 occurrence(s)
- `spdalign-interpretable-riemannian-alignment-for-eeg-forward-modeling-shifts-W7220735651.pdf`: 8 occurrence(s)
- `decoding-human-attentive-states-from-spatial-temporal-eeg-patches-using-transformers-W4416961664.pdf`: 7 occurrence(s)
- `eisatc-fusion-inception-self-attention-temporal-convolutional-network-fusion-for-motor-imagery-eeg-d-W4393241373.pdf`: 6 occurrence(s)
- `an-enhanced-source-free-unsupervised-domain-adaptation-framework-for-cross-dataset-eeg-emotion-recog-W7166536328.pdf`: 6 occurrence(s)
- `explaining-hyperbolic-neural-networks-via-geometry-aware-relevance-propagation-W7214719430.pdf`: 5 occurrence(s)
- `a-review-on-eeg-based-multimodal-learning-for-emotion-recognition-W4407572492.pdf`: 5 occurrence(s)
- `multimodal-deep-learning-for-driver-monitoring-integrating-eeg-and-vision-for-robust-drowsiness-dete-W7112463353.pdf`: 5 occurrence(s)
- `eeg-based-emotion-recognition-a-tutorial-and-review-W4220866631.pdf`: 4 occurrence(s)

## Suspected BM25 keywords

These are heuristic indicators from terms in cases with early non-gold results.

- `eeg`: 431
- `table`: 156
- `heegnet`: 146
- `conformer`: 140
- `transformer`: 121
- `hyperbolic`: 115
- `adaptation`: 107
- `emotion`: 99
- `accuracy`: 99
- `reported`: 98
- `attention`: 88
- `latte`: 81
- `compare`: 74
- `domain`: 72
- `eeg-moce`: 68
- `recognition`: 66
- `alignment`: 58
- `learning`: 57
- `hybra`: 57
- `balanced`: 54
- `multimodal`: 49
- `geometry`: 46
- `according`: 44
- `source-free`: 43
- `components`: 42
- `riemannian`: 42
- `ablation`: 42
- `cross-subject`: 41
- `temporal`: 40
- `when`: 39

## Failed answers / possible false refusals

- `conformer_attention`
- `hyperbolic_brain_network`

## Interpretation

BM25 suspects are diagnostic signals, not proof that a single keyword caused an error. Inspect the corresponding top_results and rerun retrieval after changing weights or chunking.
