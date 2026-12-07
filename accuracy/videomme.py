"""Run the Qwen3-VL Video-MME evaluation with a bounded preprocessing queue."""
import gc
import json
import os
from queue import Queue
import sys
from threading import Thread
import time
import traceback
from types import SimpleNamespace

from methods import CFG, MODELS, RESEARCH, REVISIONS, options, setup_runtime
from video_data import prepare


def settings(method, duration):
    config = options("videomme", "qwen", method)
    files = CFG / "video"
    if method == "minference":
        if duration == "short":
            config["pattern"] = str(files / "minf-short.json")
        config["env"].update(MINFERENCE_CONFIG_PATH=config["pattern"], MINFERENCE_STARTING_LAYER="0")
    return config


def configure(model, method, config, sample):
    if method == "dense":
        return
    if method.startswith("silenus-"):
        if method == "silenus-bf16":
            from video_input import patch_block16_dynamic
            module = patch_block16_dynamic(model)
        else:
            from video_lowbit import patch_block16_lowbit
            module = patch_block16_lowbit(model)
            module.configure_block16_lowbit_runtime(
                lowbit_scheme=config["lowbit_scheme"], lowbit_prob_scheme=config["lowbit_prob_scheme"],
                fixed_scale_path=config["fixed_scale_path"],
            )
        module.ATTENTION_FORWARD_CONFIG = {
            "starting_layer": 0, "is_search": False, "config_path": config["heads"],
            "vision_ranges": sample.vision_ranges, "text_ranges": sample.text_ranges,
            "frame_ranges": sample.frame_ranges, "frame_size": sample.frame_size,
        }
        return

    from qwen3vl_sparse_adapters import SparseMethodConfig, patch_qwen3vl_sparse

    patch_qwen3vl_sparse(model, SparseMethodConfig(
        method=method.replace("-", "_"),
        minference_config_path=config.get("pattern"),
        minference_dense_below=8192,
    ))


def summarize(rows, planned):
    ok = [row for row in rows if row["error"] is None]
    correct = sum(bool(row["correct"]) for row in ok)
    return {
        "planned": planned, "total": len(rows), "successful": len(ok),
        "failed": len(rows) - len(ok), "correct": correct,
        "accuracy": 100 * correct / planned,
        "accuracy_on_success": 100 * correct / len(ok) if ok else None,
    }


def evaluate_split(model, processor, job, duration, out):
    import torch
    import video_input as pipeline

    config = settings(job["method"], duration)
    setup_runtime(config)
    data, records = prepare(duration, job["limit"], job["video_dir"])
    args = SimpleNamespace(fps=1.0, nframe=1024, target_tokens=129500, max_new_tokens=16)
    out.mkdir()
    (out / "config.json").write_text(json.dumps(config | vars(args), indent=2) + "\n")
    samples = Queue(maxsize=1)
    worker = Thread(
        target=pipeline.producer_loop, args=(samples, processor, str(data), records, args), daemon=True
    )
    originals = pipeline.snapshot_attention_forwards(model)
    worker.start()
    rows = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8", buffering=1) as handle:
        while True:
            sample = samples.get()
            if isinstance(sample, pipeline.StopItem):
                break
            generation = None
            error, trace = sample.error, sample.traceback
            started = time.perf_counter()
            try:
                if error is None:
                    configure(model, job["method"], config, sample)
                    generation = pipeline.generate_for_sample(model, processor.tokenizer, sample, args)
                    torch.cuda.synchronize()
            except Exception as exc:
                error, trace = f"{type(exc).__name__}: {exc}", traceback.format_exc()
            finally:
                pipeline.restore_attention_forwards(model, originals)
            row = pipeline.record_result(job["method"], sample, generation, time.perf_counter() - started, error, trace)
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            print(f"Video-MME {duration} {job['method']} {len(rows)}/{len(records)} "
                  f"index={row['index']} correct={row['correct']} error={row['error'] or '-'}", flush=True)
            del sample
            gc.collect()
            torch.cuda.empty_cache()
    worker.join()
    summary = summarize(rows, len(records))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Video-MME {duration} {job['method']} accuracy {summary['accuracy']:.2f}% "
          f"({summary['correct']}/{summary['planned']}, {summary['failed']} failed)", flush=True)
    return summary


def evaluate(job, out):
    setup_runtime(settings(job["method"], job["durations"][0]))
    # Use the video kernels shared with the trace exporter.
    sys.path.insert(0, str(RESEARCH / "VLM/Qwen3-VL"))
    sys.path.insert(0, str(CFG / "video/vendor"))
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    import cv2
    import decord
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import video_input as pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Video-MME requires a visible CUDA GPU")
    path = job["checkpoint"]
    kwargs = {"revision": REVISIONS["qwen"]} if path == MODELS["qwen"] else {}
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, **kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype="auto", device_map={"": 0}, attn_implementation="flash_attention_2",
        trust_remote_code=True, **kwargs,
    ).eval()
    pipeline.patch_visual_fastpath(model)
    pipeline.patch_decode_rope(model)
    pipeline.patch_language_mlp_chunk(model)
    pipeline.patch_language_norm_chunk(model)
    results = {}
    for duration in job["durations"]:
        results[duration] = evaluate_split(model, processor, job, duration, out / duration)
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(row["successful"] != row["planned"] for row in results.values()):
        raise RuntimeError("Video-MME has incomplete or failed predictions. See the method summaries.")

