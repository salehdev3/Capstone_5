# Phase 2 feedback follow-up

These supplements apply to the scored M4, M5 and M8 release. Its acceptance metrics use development-informed historical data.

| Feedback item | Evidence |
| --- | --- |
| M4 refined threshold selection | [Original reported operating point](reported_operating_point.csv). This transcription records the documented 0.045 row. The full refined CSV is generated from the frozen M4 checkpoint and the 1,208 selection-validation images by the follow-up notebook. |
| M4 test false positives | [All-test counts by image appearance](false_positives_by_appearance.csv). The visually reviewed error gallery covers 11 of 170 false-positive boxes. The notebook recreates the full list and geometry-based provisional labels for visual review. |
| M5 policy selection | The report and slides identify the 40-image final mask evaluation as development-informed. The fallback was designed after examining historical-test misses. |
| M5 final 224-pixel AP | The notebook computes COCO instance AP from the 40 original mask references and final-policy outputs, ranked by M4 confidence. The older Recovery v2 AP and final guided IoU have their own provenance. |
| M8 export and parity | [Crop proposal parity](crop_parity.json) checks 41 real validation crops. The classifier and prompting/refinement remain native in service. The notebook can export and compare both classifier heads with the trained Drive checkpoints. |
| M8 real-image timing | [PyTorch](detector_benchmark/pytorch_cpu/benchmark.json) and [ONNX](detector_benchmark/onnx_cpu/benchmark.json) detector timing use batch 1, 40 real validation images, 10 warm-ups and 100 timed calls including decode, preprocessing and NMS. RSS is cumulative within the same process. The notebook measures the deployed full pipeline in a dedicated subprocess. |
| M8 verdict | The slides and report give 498/501 on retained positive frames and 498/586 in the worst case if all 85 excluded positives were missed. Species results show both class averages and empty-frame results show their denominator. |

Run [Run_Feedback_Followup.ipynb](../../Run_Feedback_Followup.ipynb) with the original project Drive mounted. It saves each stage in a separate folder, along with execution status. Keep camera-trap images, checkpoints and the false-positive review gallery in Drive. Review the assigned categories against the original frames before presenting them as a visually verified taxonomy.
