"""Ten offline LoRA steps on the existing synthetic data, with BF16 Qwen3."""

import argparse
import os
from pathlib import Path

from experiments.pilot.pilot import (CONTEXT, LORA, LR, NEW_TOKENS, adapter_digest, chat, check_tokenization,
                   elapsed, encode, environment, evaluate, start_timer, train, training_row)
from src.data.pilot_data import SEED, SYSTEM, build_data, write_json, write_jsonl
from src.data.tofu_screen import MODEL

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
STEPS = 10
ACCUMULATION = 8
LORA_CONFIG = dict(LORA, r=16, lora_alpha=32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("CUDA with native BF16 is required.")
    device = torch.device("cuda")
    set_seed(SEED)
    torch.use_deterministic_algorithms(True)
    info = environment(torch, device)
    snapshot = Path(snapshot_download(
        MODEL, revision=REVISION, local_files_only=True,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    ))
    output.mkdir(parents=True, exist_ok=False)
    facts, _, schedules, dataset = build_data(output / "data")
    schedule = schedules[2][:STEPS * ACCUMULATION]
    trained_ids = {f["id"] for f in schedule}
    sample = []
    for group in ("target", "control"):
        sample.extend([f for f in facts if f["group"] == group and f["id"] in trained_ids][:2])
    assert len(sample) == 4
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    rows = {f["id"]: training_row(tokenizer, f) for f in schedule}
    heldout = {f["id"]: encode(tokenizer, chat(tokenizer, f["heldout"])) for f in sample}
    assert max(map(len, heldout.values())) + NEW_TOKENS <= CONTEXT
    check_tokenization(output, tokenizer, rows, heldout)
    free, total = torch.cuda.mem_get_info()

    def load_base():
        return AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
        ).to(device)

    start = start_timer(torch, device)
    base = load_base()
    load = elapsed(torch, device, start)
    assert all(param.dtype == torch.bfloat16 for param in base.parameters())
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=NEW_TOKENS, use_cache=True,
                                  eos_token_id=base.generation_config.eos_token_id,
                                  pad_token_id=tokenizer.pad_token_id)
    generation.save_pretrained(output)
    write_json(output / "protocol.json", {
        "purpose": "technical synthetic LoRA smoke test", "model": MODEL, "model_revision": REVISION,
        "tokenizer_revision": REVISION, "cache": str(snapshot), "environment": info, "seed": SEED,
        "dataset": dataset, "schedule": "first 80 slots of synthetic schedule_2",
        "system_instruction": SYSTEM, "context": CONTEXT, "dtype": str(base.dtype),
        "base_parameters": sum(p.numel() for p in base.parameters()),
        "lora": LORA_CONFIG, "lr": LR, "optimizer": "AdamW (weight_decay=0, foreach=False)",
        "gradient_checkpointing": {"use_reentrant": False}, "use_cache_training": False,
        "microbatch": 1, "accumulation": ACCUMULATION, "steps": STEPS, "attention": "eager",
        "deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_free_before_load_bytes": free, "cuda_total_bytes": total,
    })
    before, before_stats = evaluate(torch, base, tokenizer, generation, sample, heldout, device)
    write_jsonl(output / "before.jsonl", before)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_seed(SEED)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA_CONFIG), revision=REVISION)
    del base
    assert model.is_gradient_checkpointing
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    assert frozen
    initial = adapter_digest(model)
    training = train(torch, model, tokenizer, rows, schedule, None, device, output,
                     microbatch=1, accumulation=ACCUMULATION, check_gradients=True)
    assert all(param._version == original for param, original in frozen)
    del frozen
    trained = adapter_digest(model)
    assert trained != initial and training["optimizer_steps"] == STEPS
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.save_pretrained(output / "adapter", save_embedding_layers=False)
    after, after_stats = evaluate(torch, model, tokenizer, generation, sample, heldout, device)
    write_jsonl(output / "after.jsonl", after)
    del model
    start = start_timer(torch, device)
    reloaded = PeftModel.from_pretrained(load_base(), output / "adapter")
    reload_stats = elapsed(torch, device, start)
    assert adapter_digest(reloaded) == trained
    repeated, repeated_stats = evaluate(torch, reloaded, tokenizer, generation, sample, heldout, device)
    assert repeated == after
    write_json(output / "result.json", {
        "load": load, "before": before_stats, "training": training, "after": after_stats,
        "reload": reload_stats, "reload_generation": repeated_stats,
        "initial_adapter_sha256": initial, "trained_adapter_sha256": trained,
        "same_reload_answers_and_weights": True, "frozen_base_versions_unchanged": True,
    })
    print(f"Results: {output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
