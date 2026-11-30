"""Reproduce the Phase 2 feedback evidence using frozen models and reviewed data."""

import argparse
import platform
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from common import csv_save, read, save, sha

DETECTOR_SHA = "ac38aaffe735bf7a6666866d2410f3601a93c6f9829ae6f68b7cd0117d1135e8"
CROP_SHA = "18ff2c7c2e9d68146a45a1796f96897c8139edab22d57c18717ed26cd81b8b54"
WARMUP = 10
REPEATS = 100


def verified(path, digest):
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha(path) != digest:
        raise ValueError(f"Unexpected file digest: {path}")
    return path


def image(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(f"Unreadable image: {path}")
    return frame


def benchmark(call, workload, out, scope, checkpoint, split="val_select"):
    """Decode and process real image files in a deterministic round robin."""
    for index in range(WARMUP):
        call(*workload[index % len(workload)])
    logs = []
    for index in range(REPEATS):
        path, row = workload[index % len(workload)]
        start = time.perf_counter()
        call(path, row)
        logs.append(
            dict(iteration=index + 1, id=row["id"], seconds=time.perf_counter() - start)
        )
        if (index + 1) % 20 == 0:
            print(out.name, index + 1, "/", REPEATS, flush=True)
    seconds = np.asarray([x["seconds"] for x in logs])
    p50, p95, p99 = np.quantile(seconds, [0.50, 0.95, 0.99])
    result = dict(
        split=split,
        images=len(workload),
        batch=1,
        warmup=WARMUP,
        calls=REPEATS,
        p50_seconds=float(p50),
        p95_seconds=float(p95),
        p99_seconds=float(p99),
        images_per_second=float(1 / seconds.mean()),
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        memory_scope="cumulative process peak RSS; Linux",
        cpu=platform.processor() or platform.machine(),
        os=platform.platform(),
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
        scope=scope,
        model_or_policy_sha256=checkpoint,
    )
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                result["cpu"] = line.partition(":")[2].strip()
                break
    csv_save(out / "latencies.csv", logs)
    save(out / "benchmark.json", result)
    return result


def detector_benchmark(weights, workload, out, *, onnx=False):
    from ultralytics import YOLO, __version__ as ultralytics_version
    from ultralytics.utils import torch_utils

    backend = "onnx_cpu" if onnx else "pytorch_cpu"
    torch_utils.NUM_THREADS = 1
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = YOLO(str(weights), task="detect")

    def call(path, _):
        model.predict(
            image(path),
            imgsz=640,
            rect=False,
            conf=0.045,
            iou=0.30,
            device="cpu",
            verbose=False,
        )[0].boxes.xyxyn.cpu()

    dest = out / backend
    scope = "Disk image decode, square 640 letterbox, detector forward, NMS 0.30, confidence 0.045 and normalized boxes; excludes HTTP"
    result = benchmark(call, workload, dest, scope, sha(weights))
    result.update(
        backend=backend,
        ultralytics=ultralytics_version,
        imgsz=640,
        rect=False,
        confidence=0.045,
        nms=0.30,
    )
    save(dest / "benchmark.json", result)
    return result


def export_parity(model, samples, output, checkpoint, *, label):
    import onnxruntime as ort

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        samples[:1],
        str(output),
        opset_version=17,
        dynamo=False,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(output), sess_options=options, providers=["CPUExecutionProvider"]
    )
    native, exported = [], []
    with torch.inference_mode():
        for batch in samples.split(8):
            native.append(model(batch).cpu().numpy())
            exported.append(session.run(["logits"], {"images": batch.numpy()})[0])
    a, b = np.concatenate(native), np.concatenate(exported)
    report = dict(
        component=label,
        split="val_select",
        input_shape=list(samples.shape),
        n=len(a),
        onnx_sha256=sha(output),
        checkpoint_sha256=checkpoint,
        rtol=0.001,
        atol=0.001,
        max_abs=float(np.max(np.abs(a - b))),
        raw_parity=bool(np.allclose(a, b, rtol=0.001, atol=0.001)),
    )
    return a, b, report


def crop_parity(weights, workload, out):
    from crop_model import CropMask, inputs, region

    torch.set_num_threads(1)
    verified(weights, CROP_SHA)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = CropMask().eval()
    model.load_state_dict(checkpoint["weights"])
    crop_tensors = []
    for path, row in workload:
        frame = image(path)
        for box in row["boxes"]:
            crop_tensors.append(inputs(frame[region(box["xyxy"], frame.shape)]))
    a, b, report = export_parity(
        model,
        torch.stack(crop_tensors),
        out / "crop_mask.onnx",
        sha(weights),
        label="MobileNetV3 crop mask proposal",
    )
    threshold = float(checkpoint["threshold"])
    cutoff = np.log(threshold / (1 - threshold))
    a_mask, b_mask = a >= cutoff, b >= cutoff
    report.update(
        scope="Raw crop logits and thresholded pixels before guidance/SAM; real reviewed validation box crops",
        threshold=threshold,
        differing_pixels=int((a_mask != b_mask).sum()),
        pixels=int(a_mask.size),
        exact_masks=int((a_mask == b_mask).all((1, 2, 3)).sum()),
        images=len(workload),
    )
    save(out / "crop_parity.json", report)
    return report


def release_inputs(root):
    from common import MANIFEST_SHA
    from live import RUN

    manifest = verified(
        root / "phase1_source/data/cct20_team_v2/manifest.json", MANIFEST_SHA
    )
    release = root / RUN
    return read(manifest), release


def retained(rows, split):
    return [
        r
        for r in rows
        if r["split"] == split
        and (not r["animal"] or (not r.get("incomplete_boxes", True) and r["boxes"]))
    ]


def m4_detector(root):
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils

    torch_utils.NUM_THREADS = 1
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return YOLO(
        str(
            verified(
                root / "releases/Segmentation_M4_Guided_Recovery_v2/detector.pt",
                DETECTOR_SHA,
            )
        )
    )


def detect(model, path, conf):
    # The original M4 operating-point sweep uses native rectangular padding.
    boxes = model.predict(
        str(path),
        conf=conf,
        iou=0.30,
        imgsz=640,
        rect=True,
        device="cpu",
        verbose=False,
    )[0].boxes
    return boxes.xyxyn.cpu().numpy(), boxes.conf.cpu().numpy()


def score_frame(row, predicted):
    from common import pairs

    matches = pairs([b["xyxy"] for b in row["boxes"]], predicted)
    return dict(
        animal=row["animal"],
        count=len(predicted),
        tp=len(matches),
        fp=len(predicted) - len(matches),
        fn=len(row["boxes"]) - len(matches),
    )


def m4_sweep(root, out):
    from common import aggregate

    rows, _ = release_inputs(root)
    selected = retained(rows, "val_select")
    if len(selected) != 1208:
        raise ValueError(f"Unexpected selection cohort: {len(selected)}")
    thresholds = [0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
    model = m4_detector(root)
    buckets = {v: [] for v in thresholds}
    for i, row in enumerate(selected, 1):
        boxes, scores = detect(
            model, root / "images" / f"{row['id']}.jpg", thresholds[0]
        )
        for v in thresholds:
            buckets[v].append(score_frame(row, boxes[scores >= v]))
        if i % 100 == 0:
            print("M4 refined sweep", i, "/", len(selected), flush=True)
    results = [dict(conf=v, nms=0.30, **aggregate(buckets[v])) for v in thresholds]
    feasible = [r for r in results if r["animal_recall"] >= 0.99]
    chosen = (
        max(feasible, key=lambda r: (r["empty_removal"], r["f1"])) if feasible else None
    )
    csv_save(out / "refined_threshold_sweep.csv", results)
    save(
        out / "selection.json",
        dict(
            source="Reproduced validation sweep with frozen M4 weights",
            target="Maximize empty removal at animal-frame recall >= 0.99",
            split="val_select",
            imgsz=640,
            rect=True,
            original_conf=0.045,
            reproduced_conf=chosen["conf"] if chosen else None,
            detector_sha256=DETECTOR_SHA,
            note="Scores below the candidate threshold are filtered from the fixed NMS output.",
        ),
    )


def box_overlap(box, targets):
    from torchvision.ops import box_iou

    return box_iou(
        torch.tensor([box], dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32).reshape(-1, 4),
    )[0].numpy()


def m4_false_positives(root, out):
    """Classify unmatched boxes geometrically and save a visual review gallery."""
    from collections import Counter
    from PIL import Image, ImageDraw
    from common import pairs

    rows, _ = release_inputs(root)
    test = retained(rows, "test")
    if len(test) != 554:
        raise ValueError(f"Unexpected test cohort: {len(test)}")
    prior = root / "phase2_results/detection_test_predictions.json"
    archived = {r["id"]: r for r in read(prior)} if prior.is_file() else {}
    use_archive = all(r["id"] in archived for r in test)
    model = None if use_archive else m4_detector(root)
    detections = []
    counts = Counter()
    for i, row in enumerate(test, 1):
        ident = row["id"]
        path = root / "images" / f"{ident}.jpg"
        gt = [b["xyxy"] for b in row["boxes"]]
        if use_archive:
            record = archived[ident]
            if not np.array_equal(np.asarray(record["gt"]), np.asarray(gt)):
                raise ValueError(f"Reference changed for {ident}")
            predicted = record["pred"]
        else:
            predicted = detect(model, path, 0.045)[0].tolist()
        matches = pairs(gt, predicted)
        matched_gt, matched = (
            (set(v) for v in zip(*matches)) if matches else (set(), set())
        )
        counts.update(
            tp=len(matches), fp=len(predicted) - len(matches), fn=len(gt) - len(matches)
        )
        extras = []
        for j, box in enumerate(predicted):
            if j in matched:
                continue
            overlaps = box_overlap(box, gt)
            best = int(overlaps.argmax()) if len(overlaps) else None
            iou = float(overlaps[best]) if best is not None else 0.0
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            part = any(
                gt[k][0] <= cx <= gt[k][2] and gt[k][1] <= cy <= gt[k][3]
                for k in matched_gt
            )
            if part or any(overlaps[k] >= 0.5 for k in matched_gt):
                category = "duplicate_or_body_part"
            elif iou >= 0.10:
                category = "localization"
            else:
                category = "background_candidate"
            detections.append(
                dict(
                    image_id=ident,
                    box_index=j,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    max_iou=iou,
                    category=category,
                    reviewed_category="",
                    review_notes="",
                )
            )
            extras.append((j, box))
        if extras:
            gallery = out / "false_positive_gallery"
            gallery.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as original:
                panel = original.convert("RGB")
            panel.thumbnail((960, 720))
            w, h = panel.size
            draw = ImageDraw.Draw(panel)
            for box in gt:
                draw.rectangle(
                    tuple(v * d for v, d in zip(box, (w, h, w, h))),
                    outline="lime",
                    width=3,
                )
            for j, box in extras:
                x1, y1, x2, y2 = (v * d for v, d in zip(box, (w, h, w, h)))
                draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
                draw.text(
                    (x1, max(0, y1 - 15)),
                    str(j),
                    fill="yellow",
                    stroke_width=1,
                    stroke_fill="black",
                )
            panel.save(gallery / f"{ident}.jpg", quality=90)
        if i % 100 == 0:
            print("M4 false positives", i, "/", len(test), flush=True)
    if counts != dict(tp=450, fp=170, fn=58):
        raise ValueError(
            f"Predictions do not reproduce the submitted detector counts: {dict(counts)}"
        )
    csv_save(out / "false_positive_review.csv", detections)
    totals = Counter(r["category"] for r in detections)
    save(
        out / "false_positive_summary.json",
        dict(
            split="historical test",
            frames=len(test),
            **counts,
            taxonomy=dict(totals),
            reproduces_report=counts == dict(tp=450, fp=170, fn=58),
            detector_sha256=DETECTOR_SHA,
            confidence=0.045,
            nms=0.30,
            imgsz=640,
            source=(
                "Archived test predictions" if use_archive else "Frozen detector replay"
            ),
            scope="Geometric provisional labels. Background candidates require image review for unannotated animals.",
        ),
    )


def mask_ap(root, out, repo):
    from pycocotools import mask as coco_mask
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from common import raster, table
    from live import initialize

    rows, release = release_inputs(root)
    policy_file = release / "policy.json"
    policy = read(policy_file)
    if (
        policy["crop_student"]["sha256"] != CROP_SHA
        or policy["mask"]["sam"]["size"] != 224
    ):
        raise ValueError("The final 224-pixel mask policy is required")
    digest = sha(policy_file)
    if read(release / "decision.json")["policy_sha256"] != digest:
        raise ValueError("The mask policy differs from the evaluated release")
    reference = table(repo / "evidence/guided_masks_per_image.csv")
    if len(reference) != 40:
        raise ValueError("The 40 historical reference masks are required")
    by_id = {r["id"]: r for r in rows if r["split"] == "test"}
    labels = [
        (
            by_id[r["id"]],
            verified(
                root / "segmentation/labels/test" / f"{r['id']}.txt", r["label_sha256"]
            ),
        )
        for r in reference
    ]
    saved = release / "historical_masks/predictions.json"
    source_policy = digest
    parent = root / "phase2_results/guided_crop_trials/20261120T215901842322Z"
    parent_predictions = parent / "224/historical_masks/predictions.json"
    if not saved.is_file() and parent_predictions.is_file():
        parent_policy = verified(
            parent / "224/policy.json", policy["parent_policy_sha256"]
        )
        prior = read(parent_policy)
        mask_inputs = (
            "detector",
            "animal_classifier",
            "animal_temperature",
            "mask",
            "mask_mode",
            "encoder_precision",
            "mask_helper_sha256",
        )
        if (
            any(prior[k] != policy[k] for k in mask_inputs)
            or prior["crop_student"]["sha256"] != CROP_SHA
        ):
            raise ValueError("Archived parent mask inputs differ from the final policy")
        saved, source_policy = parent_predictions, sha(parent_policy)
    if saved.is_file():
        outputs = {r["id"]: r for r in read(saved)}
        if set(outputs) != set(r["id"] for r, _ in labels) or any(
            r["segmentation"]["policy_sha256"] != source_policy
            for r in outputs.values()
        ):
            raise ValueError(
                "Archived masks differ from the frozen policy or evaluation cohort"
            )
    else:
        pipeline, _ = initialize(root)
        outputs = {}
        for i, (row, _) in enumerate(labels, 1):
            ident = row["id"]
            outputs[ident] = pipeline.process_frame(
                root / "images" / f"{ident}.jpg", row
            )
            if i % 10 == 0:
                print("M5 final-policy masks", i, "/", len(labels), flush=True)

    images, references, predictions = [], [], []
    for image_id, (row, label) in enumerate(labels, 1):
        w, h = row["width"], row["height"]
        images.append(dict(id=image_id, width=w, height=h))
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            polygon = np.fromstring(line, sep=" ")[1:].reshape(-1, 2)
            encoded = coco_mask.encode(
                np.asfortranarray(raster([polygon], w, h), dtype=np.uint8)
            )
            references.append(
                dict(
                    id=len(references) + 1,
                    image_id=image_id,
                    category_id=1,
                    segmentation=encoded,
                    bbox=coco_mask.toBbox(encoded).tolist(),
                    area=int(coco_mask.area(encoded)),
                    iscrowd=0,
                )
            )
        for obj in outputs[row["id"]]["objects"]:
            polygon = obj.get("polygon_normalized", [])
            if len(polygon) < 3:
                continue
            encoded = coco_mask.encode(
                np.asfortranarray(raster([polygon], w, h), dtype=np.uint8)
            )
            predictions.append(
                dict(
                    image_id=image_id,
                    category_id=1,
                    segmentation=encoded,
                    score=obj["detector_confidence"],
                )
            )
    truth = COCO()
    truth.dataset = dict(
        images=images,
        categories=[dict(id=1, name="animal")],
        annotations=references,
        info={},
    )
    truth.createIndex()
    if predictions:
        evaluation = COCOeval(truth, truth.loadRes(predictions), "segm")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
        ap, ap50 = map(float, evaluation.stats[:2])
    else:
        ap = ap50 = 0.0
    save(
        out / "final_224_mask_ap.json",
        dict(
            mask_map50_95=ap,
            mask_map50=ap50,
            images=len(images),
            instances=len(references),
            predicted_masks=len(predictions),
            sam_crop_size=224,
            policy_sha256=digest,
            scope="Accepted instance masks on development-informed historical test; ranking by M4 confidence",
            source=(
                "Archived predictions with identical mask inputs"
                if saved.exists()
                else "Frozen policy replay"
            ),
            source_policy_sha256=source_policy,
            reference_sha256=sha(repo / "evidence/guided_masks_per_image.csv"),
        ),
    )


def workload(root):
    rows, _ = release_inputs(root)
    pool = sorted(retained(rows, "val_select"), key=lambda row: row["id"])
    positives = [r for r in pool if r["animal"]]
    negatives = [r for r in pool if not r["animal"]]
    indexes = np.linspace(0, len(positives) - 1, 30, dtype=int)
    selected = [positives[i] for i in indexes] + negatives[:10]
    return [(root / "images" / f"{r['id']}.jpg", r) for r in selected]


def pipeline_benchmark(root, out):
    from live import initialize

    pipeline, _ = initialize(root)
    report = benchmark(
        pipeline.process_frame,
        workload(root),
        out,
        "Final CPU pipeline incl. disk decode, detector, NMS, classifier and guided SAM; excludes HTTP",
        pipeline.policy_sha256,
    )
    report.update(
        detector=pipeline.config["detector"],
        sam_size=pipeline.config["mask"]["sam"]["size"],
    )
    save(out / "benchmark.json", report)


def classifier_parity(root, out):
    from common import crop, normalized
    from live import RUN
    from runtime import Classifier
    from scipy.special import softmax

    release = root / RUN
    policy = read(release / "policy.json")
    if sha(release / "policy.json") != read(release / "decision.json")["policy_sha256"]:
        raise ValueError("Classifier policy differs from the evaluated release")
    spec = policy["animal_classifier"]
    path = verified(Path(spec["path"]), spec["sha256"])
    classifier = Classifier(path, "cpu", spec["architecture"])

    # Export the same feature extractor with both production heads attached.
    class BothHeads(torch.nn.Module):
        def __init__(self, net, coefficients):
            super().__init__()
            self.features = net.features
            self.classifier = torch.nn.Sequential(*list(net.classifier)[:-1])
            self.animal_head = net.classifier[-1]
            self.register_buffer(
                "weight", torch.from_numpy(coefficients["weight"]).float()
            )
            self.register_buffer("bias", torch.from_numpy(coefficients["bias"]).float())

        def forward(self, x):
            x = self.features(x)
            x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
            x = self.classifier(x)
            return torch.cat(
                (self.animal_head(x), x @ self.weight.T + self.bias), dim=1
            )

    torch.set_num_threads(1)
    head = policy["species_head"]
    with np.load(verified(Path(head["path"]), head["sha256"])) as coefficients:
        model = BothHeads(classifier.net, coefficients).eval()
    samples = []
    for frame_path, row in workload(root):
        frame = image(frame_path)
        boxes = [v["xyxy"] for v in row["boxes"]] or [[0.25, 0.25, 0.75, 0.75]]
        samples.extend(normalized(crop(frame, b)).transpose(2, 0, 1) for b in boxes)
    a, b, report = export_parity(
        model,
        torch.from_numpy(np.stack(samples)),
        out / "classifier.onnx",
        spec["sha256"],
        label="ConvNeXt animal and species heads",
    )
    report.update(
        species_head_sha256=head["sha256"],
        animal_gate_matches=int(
            (
                (
                    1 - softmax(a[:, :15] / policy["animal_temperature"], axis=1)[:, 14]
                    >= policy["detector"]["animal_min"]
                )
                == (
                    1 - softmax(b[:, :15] / policy["animal_temperature"], axis=1)[:, 14]
                    >= policy["detector"]["animal_min"]
                )
            ).sum()
        ),
        species_argmax_matches=int((a[:, 15:].argmax(1) == b[:, 15:].argmax(1)).sum()),
    )
    save(out / "classifier_parity.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "stage",
        choices=("sweep", "false-positives", "mask-ap", "pipeline", "classifier"),
    )
    args = parser.parse_args()
    if args.stage == "mask-ap":
        mask_ap(args.root, args.out, Path(__file__).resolve().parents[1])
        return
    stages = {
        "sweep": m4_sweep,
        "false-positives": m4_false_positives,
        "pipeline": pipeline_benchmark,
        "classifier": classifier_parity,
    }
    stages[args.stage](args.root, args.out)


if __name__ == "__main__":
    main()
