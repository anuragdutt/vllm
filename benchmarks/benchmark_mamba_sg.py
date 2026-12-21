# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Compare Mamba-1/Jamba TP and split generation on identical GPUs.

Example from the repo root:
    NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee \
        .venv/bin/python benchmarks/benchmark_mamba_sg.py \
        --model state-spaces/mamba-2.8b-hf --include-fixed --output results.json

The model must fit the requested precision. For large FP32 models use
--enforce-eager with --cpu-offload-gb. Timings include any offload cost.
Use --sg-custom-projections only to measure the optional SG kernels.
Expert parallelism, if enabled, applies to both layouts.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

import torch

PROMPTS = [
    "The capital of Germany is",
    "In the morning, the river",
    "The mathematician explained the proof and then wrote on the board",
    "In a surprising discovery, scientists found",
]


class InspectCache:
    def sg_cache_layout(self):
        from vllm.v1.kv_cache_interface import MambaSpec

        return {
            "ssm_layers": sum(
                isinstance(spec, MambaSpec)
                for spec in self.get_kv_cache_spec().values()
            ),
            "weight_bytes": sum(p.nbytes for p in self.get_model().parameters()),
            "cache_blocks": self.model_runner.kv_cache_config.num_blocks,
            "cache_groups": len(self.model_runner.kv_cache_config.kv_cache_groups),
        }


def _logits(requests, vocab_size):
    rows = []
    for request in requests:
        raw = request.outputs[0].logprobs
        request_rows = []
        for start, end in zip(raw.start_indices, raw.end_indices, strict=True):
            # FlatLogprobs can include the sampled token twice.
            row = torch.full((vocab_size,), torch.nan)
            row[torch.tensor(raw.token_ids[start:end])] = torch.tensor(
                raw.logprobs[start:end]
            )
            if not torch.isfinite(row).all():
                raise ValueError("Incomplete or non-finite raw logits")
            request_rows.append(row)
        rows.append(torch.stack(request_rows))
    return torch.stack(rows)


def _run(args, layout, path):
    from transformers import AutoTokenizer

    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        {"prompt_token_ids": tokenizer.encode(prompt, add_special_tokens=False)}
        for prompt in PROMPTS
    ]
    kw = {}
    if args.pack_jamba_experts:
        kw.update(
            hf_overrides={"jamba_bf16_expert_storage": True},
            moe_backend="triton",
        )
    if layout != "tp":
        kw.update(
            enable_sg_parallel=True,
            tensor_parallel_gate_size=args.gate,
            tensor_parallel_ssm_size=args.tp - args.gate,
            sg_rotate_roles=layout == "rotated",
            sg_custom_projections=args.sg_custom_projections,
        )
    if not args.enforce_eager:
        kw["compilation_config"] = {
            "mode": 0,
            "cudagraph_capture_sizes": [1, 2, 4],
            "cudagraph_mode": "FULL_DECODE_ONLY",
        }
    llm = LLM(
        args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.enable_expert_parallel,
        distributed_executor_backend="mp",
        enforce_eager=args.enforce_eager,
        cpu_offload_gb=args.cpu_offload_gb,
        skip_tokenizer_init=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        kv_cache_memory_bytes=512 * 1024**2,
        logprobs_mode="raw_logits",
        max_logprobs=-1,
        worker_extension_cls="benchmark_mamba_sg.InspectCache",
        disable_log_stats=False,
        **kw,
    )
    result = {"ranks": llm.collective_rpc("sg_cache_layout"), "timings": {}}
    sampling = dict(temperature=0, ignore_eos=True, detokenize=False)
    check = llm.generate(
        prompts,
        SamplingParams(max_tokens=4, logprobs=-1, flat_logprobs=True, **sampling),
        use_tqdm=False,
    )
    result["ids"] = [list(r.outputs[0].token_ids) for r in check]
    logits = _logits(check, llm.llm_engine.model_config.get_vocab_size())
    params = SamplingParams(max_tokens=args.tokens, **sampling)
    for batch in args.batches:
        inputs = prompts[:batch]
        llm.generate(inputs, params, use_tqdm=False)
        decode, total = [], []
        for _ in range(args.repeats):
            start = time.perf_counter()
            out = llm.generate(inputs, params, use_tqdm=False)
            total.append((time.perf_counter() - start) * 1000)
            assert len(out) == batch
            assert all(len(r.outputs[0].token_ids) == args.tokens for r in out)
            elapsed = max(
                r.metrics.last_token_ts - r.metrics.first_token_ts for r in out
            )
            assert elapsed > 0
            decode.append(elapsed * 1000 / (args.tokens - 1))
        result["timings"][batch] = {
            "decode_ms": median(decode),
            "request_ms": median(total),
            "decode_samples_ms": decode,
            "request_samples_ms": total,
            "ids": [list(r.outputs[0].token_ids) for r in out],
        }
        print(
            layout,
            batch,
            "decode ms",
            median(decode),
            "request ms",
            median(total),
            flush=True,
        )
    torch.save((result, logits), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--gate", type=int, default=2)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--cpu-offload-gb", type=float, default=0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--include-fixed", action="store_true")
    parser.add_argument(
        "--sg-custom-projections",
        action="store_true",
        help="Enable the optional split-only projection kernels and weight packing.",
    )
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument(
        "--pack-jamba-experts",
        action="store_true",
        help="Keep BF16 Jamba experts in checkpoint precision for all FP32 runs.",
    )
    parser.add_argument(
        "--batches", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 4]
    )
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="mamba_sg.json")
    parser.add_argument(
        "--save-logits",
        action="store_true",
        help="Save each layout's raw FP32 logits next to the JSON report.",
    )
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.enable_expert_parallel and args.pack_jamba_experts:
        parser.error("--pack-jamba-experts does not support expert parallelism")
    if args.worker:
        return _run(args, *args.worker)
    if args.tokens < 2 or args.repeats < 1 or not 0 < args.gate < args.tp:
        parser.error("Require tokens >= 2, repeats >= 1 and 0 < gate < tp")

    report = {"settings": vars(args), "prompts": PROMPTS}
    layouts = ["tp", "fixed", "rotated"] if args.include_fixed else ["tp", "rotated"]
    with tempfile.TemporaryDirectory() as tmp:
        for layout in layouts:
            # Isolate the engine and all GPU allocations between runs.
            path = Path(tmp) / layout
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    *sys.argv[1:],
                    "--worker",
                    layout,
                    str(path),
                ],
                check=True,
            )
            data, logits = torch.load(path, weights_only=True)
            if args.save_logits:
                torch.save(logits, Path(args.output).with_suffix(f".{layout}.pt"))
            report[layout] = data
            if layout == "tp":
                reference = logits
            else:
                # A different sampled token changes *subsequent* input histories.
                equal = torch.tensor(data["ids"]) == torch.tensor(report["tp"]["ids"])
                matched = torch.ones_like(equal)
                matched[:, 1:] = equal[:, :-1].cumprod(1).bool()
                delta = (logits[matched] - reference[matched]).double()
                data["accuracy"] = {
                    "same_tokens": bool(equal.all()),
                    "same_timing_tokens": all(
                        timing["ids"] == report["tp"]["timings"][batch]["ids"]
                        for batch, timing in data["timings"].items()
                    ),
                    "elements": delta.numel(),
                    "rmse": delta.square().mean().sqrt().item(),
                    "max_abs": delta.abs().max().item(),
                }
                for batch, timing in data["timings"].items():
                    baseline = report["tp"]["timings"][batch]
                    for key in ("decode", "request"):
                        timing[f"{key}_speedup"] = (
                            baseline[f"{key}_ms"] / timing[f"{key}_ms"]
                        )
                print(layout, data["accuracy"], flush=True)
            Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    for layout in layouts[1:]:
        accuracy = report[layout]["accuracy"]
        if (
            not accuracy["same_tokens"]
            or not accuracy["same_timing_tokens"]
            or accuracy["rmse"] > 1e-3
        ):
            raise SystemExit(f"{layout} failed the token or logit check")


if __name__ == "__main__":
    main()
