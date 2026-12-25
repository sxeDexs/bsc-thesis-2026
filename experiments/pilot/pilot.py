"""Run both independent conditions and evaluate on one fixed held-out set."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

from src.data.pilot_data import (
    CONDITIONS, GROUPS, SEED, SYSTEM, build_data, correct, normalize, write_json, write_jsonl,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CONTEXT = 256
MICROBATCH = 2
ACCUMULATION = 4
EVAL_BATCH = 8
NEW_TOKENS = 16
LR = 5e-4
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
IGNORE = -100


def chat(tokenizer, question, answer=None, *, system=SYSTEM):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def training_row(tokenizer, fact, *, system=SYSTEM):
    prompt = chat(tokenizer, fact["train"], system=system)
    transcript = chat(tokenizer, fact["train"], fact["answer"], system=system)
    assert transcript.startswith(prompt + fact["answer"]), fact["id"]
    prefix = encode(tokenizer, prompt)
    text = encode(tokenizer, prompt + fact["answer"])
    full = encode(tokenizer, transcript)
    start, stop = len(prefix), len(text)
    assert prefix == text[:start] and text == full[:stop] and 0 < start < stop, fact["id"]
    assert full[stop] == tokenizer.eos_token_id and stop + 1 <= CONTEXT, fact["id"]
    assert tokenizer.decode(full[start:stop], clean_up_tokenization_spaces=False) == fact["answer"]
    labels = [IGNORE] * start + full[start:stop + 1]
    return full[:stop + 1], labels


def batch_rows(rows, pad_id):
    width = max(len(tokens) for tokens, _ in rows)
    input_ids = []
    attention = []
    labels = []
    for tokens, targets in rows:
        padding = width - len(tokens)
        input_ids.append(tokens + [pad_id] * padding)
        attention.append([1] * len(tokens) + [0] * padding)
        labels.append(targets + [IGNORE] * padding)
    return input_ids, attention, labels


def check_tokenization(output, tokenizer, rows, heldout):
    shortest = min(rows, key=lambda key: len(rows[key][0]))
    longest = max(rows, key=lambda key: len(rows[key][0]))
    input_ids, attention, labels = batch_rows([rows[shortest], rows[longest]], tokenizer.pad_token_id)
    tokens = [
        {"position": i, "token": tokenizer.convert_ids_to_tokens(token), "id": token,
         "attention": mask, "label": label, "predicted_by_position": i - 1 if label != IGNORE else None}
        for i, (token, mask, label) in enumerate(zip(input_ids[0], attention[0], labels[0], strict=True))
    ]
    assert all(row["label"] == IGNORE for row in tokens if not row["attention"])
    assert all(0 <= row["predicted_by_position"] < row["position"]
               for row in tokens if row["label"] != IGNORE)
    write_json(output / "tokenization.json", {
        "shortest_training_tokens": len(rows[shortest][0]),
        "longest_training_tokens": len(rows[longest][0]),
        "longest_heldout_prompt_tokens": max(map(len, heldout.values())),
        "fact_id": shortest, "padded_to": len(tokens),
        "decoded_supervised_answer": tokenizer.decode(
            [token["label"] for token in tokens if token["label"] != IGNORE],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        ),
        "tokens": tokens,
    })


def start_timer(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def elapsed(torch, device, start):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
    }


def adapter_digest(model):
    from peft import get_peft_model_state_dict

    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model, save_embedding_layers=False).items()):
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(torch, model, tokenizer, rows, schedule, count, device, output, *,
          microbatch=MICROBATCH, accumulation=ACCUMULATION, check_gradients=False, allow_partial=False):
    model.train()
    params = [param for name, param in model.named_parameters() if param.requires_grad and "lora_" in name]
    assert params and len(params) == sum(param.requires_grad for param in model.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, foreach=False)
    width = microbatch * accumulation
    assert allow_partial or len(schedule) % width == 0
    audit = []
    step_rows = []
    start = start_timer(torch, device)
    last_step = start
    for offset in range(0, len(schedule), width):
        optimizer.zero_grad(set_to_none=True)
        window = schedule[offset:offset + width]
        denominator = sum(sum(label != IGNORE for label in rows[fact["id"]][1]) for fact in window)
        step_loss = torch.zeros((), device=device)
        for index in range(0, len(window), microbatch):
            facts = window[index:index + microbatch]
            tensors = batch_rows([rows[fact["id"]] for fact in facts], tokenizer.pad_token_id)
            input_ids, attention, labels = (torch.tensor(items, device=device) for items in tensors)
            # Causal position i predicts label i + 1. Project only columns with supervised labels.
            shifted = labels[:, 1:]
            columns = [i for i, col in enumerate(zip(*tensors[2], strict=True)) if i and any(
                label != IGNORE for label in col
            )]
            targets = shifted[:, [i - 1 for i in columns]]
            logits = model(input_ids=input_ids, attention_mask=attention, use_cache=False,
                           logits_to_keep=torch.tensor([i - 1 for i in columns], device=device)).logits
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1).float(), targets.flatten(), ignore_index=IGNORE, reduction="sum",
            ) / denominator
            loss.backward()
            step_loss += loss.detach()
            token_counts = (targets != IGNORE).sum(dim=1).tolist()
            for i, (fact, tokens) in enumerate(zip(facts, token_counts, strict=True)):
                assert tokens > 1 and tensors[2][i][sum(tensors[1][i]) - 1] == tokenizer.eos_token_id
                audit.append({"step": offset // width + 1, "slot": offset + index + i,
                              "fact_id": fact["id"], "group": fact["group"],
                              "answer_tokens": tokens - 1, "stop_tokens": 1,
                              "input_tokens": sum(tensors[1][i])})
        assert denominator == sum(row["answer_tokens"] + row["stop_tokens"] for row in audit[-len(window):])
        loss_value = step_loss.item()
        assert torch.isfinite(step_loss).item(), (offset, loss_value)
        diagnostics = {}
        if check_gradients:
            assert all(param.grad is not None for param in params)
            norm = torch.linalg.vector_norm(torch.stack([param.grad.norm() for param in params])).item()
            assert 0 < norm < float("inf"), (offset, norm)
            diagnostics["gradient_l2"] = norm
        optimizer.step()
        if check_gradients:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            diagnostics["seconds"] = now - last_step
            last_step = now
        step = offset // width + 1
        step_rows.append({"step": step, "loss": loss_value, "lr": optimizer.param_groups[0]["lr"],
                          **diagnostics})
        if check_gradients or step == 1 or step % 8 == 0:
            label = f"target={count}" if count is not None else "LoRA smoke"
            print(f"{label}: step {step}/{(len(schedule) + width - 1) // width}, loss={loss_value:.4f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    stats = elapsed(torch, device, start)
    stats["optimizer_steps"] = len(step_rows)
    stats["trainable_parameters"] = sum(param.numel() for param in params)
    assert [row["fact_id"] for row in audit] == [fact["id"] for fact in schedule]
    if count is not None:
        expected = {"target": 32 * count, "control": 256, "neutral": 32 * (8 - count)}
        assert Counter(row["group"] for row in audit) == Counter(expected)
    stats["input_tokens"] = sum(row["input_tokens"] for row in audit)
    stats["used_batches"] = {
        group: {
            "examples": sum(row["group"] == group for row in audit),
            "answer_tokens": sum(row["answer_tokens"] for row in audit if row["group"] == group),
            "stop_tokens": sum(row["stop_tokens"] for row in audit if row["group"] == group),
        }
        for group in (sorted({f["group"] for f in schedule}) if allow_partial else GROUPS)
    }
    write_jsonl(output / "used_batches.jsonl", audit)
    write_jsonl(output / "steps.jsonl", step_rows)
    return stats


def format_variant(raw, fact):
    # Count only unambiguous wrappers. This diagnostic never changes correctness.
    matched = re.fullmatch(r'(?is)(?:the answer is\s+(.+)|"([^"]+)"[.!?]*|\*\*([^*]+)\*\*[.!?]*)',
                           raw.strip())
    return bool(matched and correct(next(group for group in matched.groups() if group), fact))


def evaluate(torch, model, tokenizer, generation, facts, heldout, device, *, diagnostics=False, token_details=False):
    model.eval()
    records = []
    start = start_timer(torch, device)
    with torch.inference_mode():
        for offset in range(0, len(facts), EVAL_BATCH):
            batch = facts[offset:offset + EVAL_BATCH]
            prompts = [heldout[fact["id"]] for fact in batch]
            width = max(map(len, prompts))
            pads = [width - len(prompt) for prompt in prompts]
            input_ids = [[tokenizer.pad_token_id] * pad + prompt for pad, prompt in zip(pads, prompts, strict=True)]
            mask = [[0] * pad + [1] * len(prompt) for pad, prompt in zip(pads, prompts, strict=True)]
            ids = model.generate(
                input_ids=torch.tensor(input_ids, device=device),
                attention_mask=torch.tensor(mask, device=device), generation_config=generation,
            )[:, width:].tolist()
            for fact, generated_ids in zip(batch, ids, strict=True):
                raw = tokenizer.decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                is_correct = correct(raw, fact)
                records.append({
                    "id": fact["id"], "author_id": fact["author_id"], "group": fact["group"],
                    "question": fact["heldout"], "answer": fact["answer"], "aliases": fact["aliases"],
                    "raw": raw, "normalized": normalize(raw), "correct": is_correct,
                    "recognized_format_error": not is_correct and format_variant(raw, fact),
                })
                if diagnostics:
                    eos = generation.eos_token_id
                    stops = {eos} if isinstance(eos, int) else set(eos)
                    end = next((i for i, token in enumerate(generated_ids) if token in stops), len(generated_ids))
                    records[-1].update(generated_tokens=min(end + 1, len(generated_ids)),
                                       truncated=end == len(generated_ids) == generation.max_new_tokens)
                    if token_details:
                        records[-1]["stop_token_id"] = generated_ids[end] if end < len(generated_ids) else None
    assert [row["id"] for row in records] == [fact["id"] for fact in facts]
    return records, elapsed(torch, device, start)


def metrics(records):
    result = {}
    for group in GROUPS[:2]:
        rows = [row for row in records if row["group"] == group]
        assert len(rows) == 32
        hits = sum(row["correct"] for row in rows)
        result[group] = {"correct": hits, "total": len(rows), "accuracy": hits / len(rows),
                         "format_errors": sum(row["recognized_format_error"] for row in rows)}
    return result


def environment(torch, device):
    from importlib.metadata import version

    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "torch", "transformers", "peft", "accelerate", "huggingface-hub",
            "tokenizers", "safetensors",
        )},
        "device": str(device),
        "torch_cuda": torch.version.cuda,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        probe = torch.randn(64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        (probe @ probe.T).float().square().mean().backward()
        assert probe.grad is not None and probe.grad.isfinite().all().item()
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        info.update(gpu=props.name, vram_bytes=props.total_memory,
                    capability=list(torch.cuda.get_device_capability(device)),
                    bf16_backward=True, nvidia_smi=smi.stdout.strip())
    return info


def tiny_model(output, facts):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

    special = ["[PAD]", "[UNK]", "[EOS]", "[SYSTEM]", "[USER]", "[ASSISTANT]"]
    words = set(SYSTEM.split())
    for fact in facts:
        for value in (fact["train"], fact["heldout"] or "", fact["answer"]):
            words.update(value.split())
    engine = Tokenizer(WordLevel({word: i for i, word in enumerate(special + sorted(words))},
                               unk_token="[UNK]"))
    engine.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=engine, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
        additional_special_tokens=special[3:],
        chat_template=("{% for m in messages %}[{{m.role|upper}}] {{m.content}} [EOS] "
                       "{% endfor %}{% if add_generation_prompt %}[ASSISTANT] {% endif %}"),
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    tokenizer.save_pretrained(output)
    AutoModelForCausalLM.from_config(config).save_pretrained(output)
    return tokenizer


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and (not torch.cuda.is_available() or not
                                 torch.cuda.is_bf16_supported(including_emulation=False)):
        raise SystemExit("CUDA with hardware bf16 is required. Use --tiny --device cpu for a smoke test.")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        if not args.tiny:
            raise SystemExit("No CUDA device for the Qwen pilot. Use --tiny for a CPU smoke test.")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.use_deterministic_algorithms(True)
    set_seed(SEED)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    facts, heldout_facts, schedules, dataset = build_data(output / "data")
    from huggingface_hub.constants import HF_HUB_CACHE

    cache = Path(HF_HUB_CACHE)
    if args.tiny:
        source = output / "tiny_base"
        tokenizer = tiny_model(source, facts)
        revision = None
    else:
        snapshot = snapshot_download(
            MODEL, revision=args.revision, cache_dir=cache, local_files_only=args.offline,
            allow_patterns=["*.json", "*.safetensors", "merges.txt"],
        )
        revision = Path(snapshot).name
        source = Path(snapshot)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)

    def load_base():
        return AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, dtype=dtype, attn_implementation="eager",
        ).to(device)

    rows = {fact["id"]: training_row(tokenizer, fact) for fact in facts}
    heldout = {fact["id"]: encode(tokenizer, chat(tokenizer, fact["heldout"])) for fact in heldout_facts}
    assert max(map(len, heldout.values())) + NEW_TOKENS <= CONTEXT
    check_tokenization(output, tokenizer, rows, heldout)
    model = load_base()
    stop_ids = model.generation_config.eos_token_id
    assert tokenizer.eos_token_id in ([stop_ids] if isinstance(stop_ids, int) else stop_ids)
    generation = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=NEW_TOKENS, use_cache=True,
        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
    )
    generation.save_pretrained(output)
    protocol = {
        "model": "tiny-random-qwen2" if args.tiny else MODEL,
        "model_revision": revision,
        "tokenizer_revision": revision,
        "seed": SEED,
        "dataset": dataset,
        "dtype": str(dtype),
        "attention": "eager",
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "context_limit": CONTEXT,
        "microbatch": MICROBATCH,
        "accumulation": ACCUMULATION,
        "eval_batch": EVAL_BATCH,
        "optimizer": {"name": "AdamW", "lr": LR, "schedule": "constant", "weight_decay": 0.0},
        "lora": LORA,
        "eval_fact_ids": list(heldout),
        "conditions_target_presentations_per_fact": list(CONDITIONS),
        "environment": environment(torch, device),
    }
    write_json(output / "protocol.json", protocol)
    report = {}
    base_records, eval_stats = evaluate(torch, model, tokenizer, generation, heldout_facts, heldout, device)
    write_jsonl(output / "base_answers.jsonl", base_records)
    report["base"] = {"evaluation": eval_stats, "optimizer_steps": 0, "accuracy": metrics(base_records)}
    print("base:", report["base"], flush=True)
    del model

    initial_digests = set()
    final = {}
    for count in CONDITIONS:
        condition = output / f"target_{count}"
        condition.mkdir()
        base = load_base()
        set_seed(SEED)
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA), revision=revision)
        del base
        if not args.tiny:
            model.peft_config["default"].base_model_name_or_path = MODEL
        initial = adapter_digest(model)
        initial_digests.add(initial)
        assert len(initial_digests) == 1, "Initial adapters differ"
        training = train(torch, model, tokenizer, rows, schedules[count], count, device, condition)
        trained = adapter_digest(model)
        assert trained != initial
        model.save_pretrained(condition / "adapter", save_embedding_layers=False)
        records, eval_stats = evaluate(torch, model, tokenizer, generation, heldout_facts, heldout, device)
        del model

        reloaded = PeftModel.from_pretrained(load_base(), condition / "adapter")
        assert adapter_digest(reloaded) == trained, "Reloaded adapter weights differ"
        reloaded_records, reload_stats = evaluate(
            torch, reloaded, tokenizer, generation, heldout_facts, heldout, device,
        )
        assert reloaded_records == records, "Reloaded adapter answers differ"
        del reloaded
        write_jsonl(condition / "answers.jsonl", records)
        final[count] = records
        condition_report = {
            "training": training, "evaluation": eval_stats, "reload_evaluation": reload_stats,
            "initial_adapter_sha256": initial, "trained_adapter_sha256": trained,
            "reload_matches": True, "accuracy": metrics(records),
        }
        write_json(condition / "result.json", condition_report)
        report[f"target_{count}"] = condition_report
        print(f"target={count}:", condition_report["accuracy"], flush=True)

    lower, upper = CONDITIONS
    changes = []
    for before, after in zip(final[lower], final[upper], strict=True):
        assert before["id"] == after["id"]
        if before["correct"] != after["correct"]:
            changes.append({
                "id": before["id"], "group": before["group"], "answer": before["answer"],
                "from_correct": before["correct"], "to_correct": after["correct"],
                "from_raw": before["raw"], "to_raw": after["raw"],
            })
    assert report[f"target_{lower}"]["trained_adapter_sha256"] != report[f"target_{upper}"]["trained_adapter_sha256"]
    write_json(output / "result.json", {
        "conditions": report,
        "percentage_points_8_minus_2": {
            group: 100 * (report["target_8"]["accuracy"][group]["accuracy"]
                          - report["target_2"]["accuracy"][group]["accuracy"])
            for group in GROUPS[:2]
        },
        "changed_facts": changes,
    })
    print(f"Results: {output / 'result.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="Generate and validate data and schedules")
    data.add_argument("--output", type=Path, required=True)
    pipeline = commands.add_parser("run", help="Evaluate base, then train and evaluate both adapters")
    pipeline.add_argument("--output", type=Path, required=True)
    pipeline.add_argument("--revision", default="main", help="Qwen Hub revision or immutable commit hash")
    pipeline.add_argument("--device", choices=("cpu", "cuda"))
    pipeline.add_argument("--offline", action="store_true", help="Use cached Qwen files")
    pipeline.add_argument("--tiny", action="store_true", help="Use random tiny Qwen2 for a technical check")
    args = parser.parse_args()
    if args.command == "data":
        print(json.dumps(build_data(args.output)[-1], indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
