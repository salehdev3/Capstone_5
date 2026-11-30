# Phase 2 feedback follow-up

The 30 November Colab export supplements the scored M4, M5 and M8 release. Its historical test results use development-informed data. See the [archive verification](colab_20261130/verification.json) for checks against the frozen project references.

| Feedback item | Evidence |
| --- | --- |
| M4 refined threshold selection | [Full 1,208-image selection-validation sweep](colab_20261130/sweep/refined_threshold_sweep.csv) and [selection rule](colab_20261130/sweep/selection.json). Confidence 0.045 at NMS 0.30 reproduced the original choice. At 0.045, animal-frame recall was 99.02% and empty removal was 28.57%. |
| M4 test false positives | The [full-test summary](colab_20261130/false-positives/false_positive_summary.json) reproduces 450 TP, 170 FP and 58 FN on 554 frames. The geometric taxonomy assigns 127 background candidates, 30 localization errors and 13 duplicates or body parts. The original gallery visually reviews 11 false positives. The full row-level Colab CSV has provisional labels and is retained in the private download. |
| M5 policy selection | The report and slides identify the 40-image final mask evaluation as development-informed. The fallback was designed after examining historical-test misses. |
| M5 final 224-pixel AP | [COCO instance AP](colab_20261130/mask-ap/final_224_mask_ap.json) is 0.43072 at IoU .50–.95 and 0.72605 at IoU .50, on 45 reference instances and 41 returned masks. The archived mask inputs match the frozen release. |
| M8 export and parity | [Classifier parity](colab_20261130/classifier/classifier_parity.json) matched 40/40 animal-gate decisions and 40/40 species labels. [Crop proposal parity](crop_parity.json) matched 41/41 thresholded masks. Production inference retains the native classifier and SAM prompt path. |
| M8 real-image timing | The [100-call full-pipeline benchmark](colab_20261130/pipeline/benchmark.json) and [raw timings](colab_20261130/pipeline/latencies.csv) use 40 real validation images, batch 1, 10 warm-ups and include preprocessing and NMS. CPU p95 was 2.110 s against the additional project target of 2.00 s. Peak process RSS was 1,263.20 MiB. Separate detector-only timings are available for [PyTorch](detector_benchmark/pytorch_cpu/benchmark.json) and [ONNX](detector_benchmark/onnx_cpu/benchmark.json). |
| M8 verdict | The slides and report give 498/501 on retained positive frames and 498/586 in the worst case if all 85 excluded positives were missed. Species results show both class averages. Empty-frame results show their denominator. |

[Run_Feedback_Followup.ipynb](../../Run_Feedback_Followup.ipynb) reproduces the follow-up using the original project Drive. The false-positive gallery and row-level review remain in Drive. Review the original frames before treating their geometry-based labels as visually verified causes.
