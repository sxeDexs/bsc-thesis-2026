"""Run the frozen three-seed TOFU experiment from independent LoRA initializations."""

import argparse
from collections import Counter
from functools import partial
import math
import os
from pathlib import Path

from src.paths import PUBLIC, RUNS, manifest_path
import shutil
import time

from experiments.calibration.extra_evaluation import DEFAULT as EXTRA_EVAL, audit as audit_extra
from src.review.extra_review import (comparison, evidence, imported, open_records, selection)
from src.review.memorization_review import items
from experiments.pilot.pilot import CONTEXT, LR, adapter_digest, chat, check_tokenization, elapsed, encode, environment, evaluate, start_timer, train, training_row
from src.data.pilot_data import write_json, write_jsonl
from src.training.tofu_memorization import (BATCH, COUNTS, DATA, EVAL, PIN, finish, freeze, load_dataset,
                               load_json, make_schedule, require, schedule_records, score, verified_result)
from src.data.tofu_screen import digest, read_rows
from src.unlearning.tofu_unlearning import (DATA_REV, LORA_CONFIG, MODEL, REF_VERSION, REVISION, SYSTEM,
                             measured_logprobs, optimize, reference_cache)
from experiments.calibration.unlearning_diagnostics import DEFAULT as DIAGNOSTICS, audit_history, coverage_schedule, diagnostic_runtime, eos_diagnostics, quality_metrics

ROOT = RUNS / "tofu-main-experiment-20261211-v1"
SEEDS = (20261204, 20261205, 20261206)
EXPOSURES = (2, 4, 8)
GROUPS = ("target", "control")
CONTROLS = 8
OPEN_SHA = "d8211ca610659578bba89e6fc56493cf53fb2a5a53ed3058872e69f5ab15d69b"
CAL_TOFU = EXTRA_EVAL / "evaluation-review/tofu-review-c3f5620fa1f5"
CAL_OPEN = EXTRA_EVAL / f"evaluation-review/open-review-{OPEN_SHA[:12]}"
METHODS = {"ga": None, "npo": 0.5}


def reference_protocol():
    path = PUBLIC / "main/protocol.json"
    require(digest(path) == "0fda505a59651622373895049dfbbaea679d2cca0c0081c5e4230bdcff23a991",
            "Published protocol changed.")
    return load_json(path)


def document_hashes():
    expected = reference_protocol()["approved_documents"]
    folder = os.environ.get("TOFU_DOCUMENTS")
    if folder:
        require({n: digest(Path(folder)/n) for n in expected} == expected, "Approved documents changed.")
    return expected


def published_calibration():
    path = PUBLIC / "main/calibration_selection.json"
    require(digest(path) == reference_protocol()["calibration_sha256"], "Calibration changed.")
    return load_json(path)


def calibrate():
    _,_,history = audit_history(load_dataset(DATA))
    audit_extra(load_dataset(DATA))
    old, closed, _, _ = evidence(EXTRA_EVAL)
    extra = load_json(CAL_TOFU / "summary.json")
    files = EXTRA_EVAL / "evaluation-review"
    require(all(digest(files/n) == h for n,h in extra["review_sha256"].items()), "Calibration review files changed.")
    author = imported(CAL_TOFU, files/"answer_review.csv", "answer_review.csv", extra["author_sha256"])
    author.update({r["id"]:r for r in load_json(files/"tofu_transfers.json")})
    stats = [verified_result(EXTRA_EVAL/s) for s in extra["states"]]
    recalculated = comparison(EXTRA_EVAL, stats, old, closed, items(EXTRA_EVAL, extra["states"]),
                              read_rows(files/"tofu_private_mapping.jsonl"), author)
    require(recalculated == extra["metrics"] and selection(recalculated) == extra["selection"]
            and extra["selection"]["complete"], "Calibration TOFU recomputation differs.")
    actual = {(r["method"],r["lr"],r["steps"]):(r["target_semantic_correct"],r["control_semantic_correct"])
              for r in recalculated if r["evaluated"] and (r["beta"] in (None,0.5))}
    expected = {
        ("ga",2e-5):[(10,23),(9,23),(7,22)], ("ga",3.5e-5):[(9,23),(7,21),(5,18)],
        ("ga",5e-5):[(9,22),(5,20),(5,17)], ("npo",2e-5):[(11,23),(9,24),(7,22)],
        ("npo",3.5e-5):[(9,23),(8,23),(5,19)], ("npo",5e-5):[(9,24),(5,19),(5,18)],
    }
    require(all([actual[m,lr,s] for s in (5,10,15)] == values for (m,lr),values in expected.items()),
            "Verified calibration counts differ from the supplied counts.")
    opened = load_json(CAL_OPEN / "open_summary.json")
    od = imported(CAL_OPEN, files/"open_review.csv", "open_review.csv", OPEN_SHA)
    imported_open = od | {r["id"]:r for r in load_json(files/"open_transfers.json")}
    from src.review.extra_review import open_axes
    open_rows = [dict(r, decision=imported_open[r["review_id"]]["decision"],
                  reused=r["review_id"] not in od, comment=imported_open[r["review_id"]]["comment"],
                  **open_axes(imported_open[r["review_id"]]["comment"]))
                 for r in read_rows(files/"open_private_mapping.jsonl")]
    observed = [r for r in open_rows if all(r[k] is not None for k in ("content","coherence","format"))]
    require(opened["author_sha256"] == OPEN_SHA and opened["metrics"] == open_rows and
            Counter(r["decision"] for r in open_rows) == {"correct":48} and len(observed) == 11 and
            sum(r["format"] == "no" for r in observed) == 3, "Final open calibration review differs.")
    return dict(tofu_sha256=extra["author_sha256"], open_sha256=OPEN_SHA, historical_csv_sha256=history["source_csv_sha256"],
                count_matrix=[dict(method=m, lr=lr, scores=v) for (m,lr),v in actual_matrix(expected).items()],
                source=[12,24], selected_step=10, learning_rate=5e-5, npo_beta=0.5,
                result=dict(ga=[5,20], npo=[5,19]), practical_shared_step=None, open_count=48,
                open_dimensionally_annotated=11, open_format_violations=3)


def actual_matrix(expected):
    return {k:[list(v) for v in values] for k,values in expected.items()}


def identities():
    for seed in SEEDS:
        for exposure in EXPOSURES:
            yield seed, exposure, f"seed-{seed}/exposure-{exposure:02}"


def forget_schedule(facts, seed):
    targets = {f["id"]:f for f in facts if f["group"] == GROUPS[0]}
    require(len(targets) == 74 and all(f["status"] == "retained" for f in targets.values()), "Wrong forgetting facts.")
    counts = Counter()
    rows = []
    for fid in coverage_schedule(list(targets), 80, seed):
        counts[fid] += 1
        fact = targets[fid]
        rows.append(dict(fact, train=fact["questions"]["original_or_atomic"], presentation=counts[fid]))
    require(Counter(counts.values()) == {1:68,2:6}, "Wrong forgetting coverage.")
    return rows


def marker(path, result):
    # All artifacts exist before the atomic publication of the manifest.
    temporary = path / "result.tmp"
    files = sorted(p for p in path.rglob("*") if p.is_file() and p != temporary)
    write_json(temporary, dict(result, sha256={p.relative_to(path).as_posix():digest(p) for p in files}))
    temporary.replace(path/"result.json")


def start_condition(path, config):
    if (path/"result.json").exists():
        result = verified_result(path)
        require(load_json(path/"configuration.json") == config, f"Condition changed: {path}")
        return result
    if path.exists():
        path.rename(path.with_name(f"{path.name}-interrupted-{time.time_ns()}"))
    path.mkdir(parents=True)
    freeze(path/"configuration.json", config)
    return None


class Experiment:
    def __init__(self, root, *, published=False):
        self.root = root
        self.facts = load_dataset(DATA, groups=GROUPS)
        self.targets = [r for r in self.facts if r["group"] == GROUPS[0]]
        require(len(self.facts) == 204 and len(self.targets) == 74, "Main data scope differs.")
        self.diag = load_json(DIAGNOSTICS/"protocol.json")
        self.task = load_json(DIAGNOSTICS/"diagnostic_questions.json")
        require(digest(DIAGNOSTICS/"diagnostic_questions.json") == self.diag["questions_sha256"], "Diagnostic tasks changed.")
        root.mkdir(parents=True,exist_ok=True)
        cal = root/"calibration_selection.json"
        # Revalidate once per process before using main results or starting GPU work.
        freeze(cal, published_calibration() if published else calibrate())
        self.es = diagnostic_runtime(self.diag)
        self.torch, self.tok, self.gen, self.device, self.snapshot, self.auto, self.peft, self.seed = self.es
        env = environment(self.torch,self.device)
        disk = shutil.disk_usage(root)
        # Byte size measured in storage_preflight.json for this LoRA configuration.
        adapter_size = 132_187_888 if published else (manifest_path(load_json(DIAGNOSTICS/"adapter_manifest.json")["exposure-04"]["path"])/
                        "adapter_model.safetensors").stat().st_size
        require(disk.free > 48*adapter_size + 2**30, "Insufficient disk for LoRA outputs.")
        freeze(root/"environment.json", env)
        storage = root/"storage_preflight.json"
        if not storage.exists():
            freeze(storage, dict(free=disk.free, approximate_adapter_bytes=adapter_size,
                                 planned_weight_files=45, planned_weight_bytes=45*adapter_size))
        freeze(root/"dataset_manifest.json", dict(retained_sha256=PIN, source_summary_sha256=digest(DATA/"summary.json"),
            fact_ids=[r["id"] for r in self.facts], counts={g:COUNTS[g] for g in GROUPS},
            authors={g:sorted({r["author_id"] for r in self.facts if r["group"]==g}) for g in GROUPS}))
        self.protocol = dict(model=MODEL, model_revision=REVISION, tokenizer_revision=REVISION, dataset_revision=DATA_REV,
            dataset_sha256=PIN, seeds=list(SEEDS), groups=list(GROUPS), exposures=list(EXPOSURES), control=CONTROLS,
            dtype="bfloat16", lora=LORA_CONFIG, attention="eager", context=CONTEXT, system=SYSTEM, epochs=1,
            generation=self.gen.to_diff_dict(), gradient_checkpointing={"use_reentrant":False},
            use_cache_training=False, microbatch=1, accumulation=BATCH, optimizer="AdamW",
            weight_decay=0, adamw_foreach=False, deterministic=True, sft_lr=LR, unlearning_lr=5e-5,
            methods=METHODS, checkpoints=[5,10], teacher_forced_stop="heldout", training_eos=True,
            heldout=[0,5,10], additional=[0,10], general_diagnostics=[0,10], tau="1/5", comparable_tolerance="1/20",
            sft_schedule="SHA-256(seed:fact_id:presentation)", forget_schedule="seeded permutations: 74 + 6",
            calibration_sha256=digest(cal), questions_sha256=self.diag["questions_sha256"],
            approved_documents=document_hashes())
        freeze(root/"protocol.json", self.protocol)
        self.rows = {f["id"]:training_row(self.tok, dict(f,train=f["questions"]["original_or_atomic"]), system=SYSTEM)
                     for f in self.facts}
        self.schedules = {}
        schedules = root/"schedules"
        schedules.mkdir(exist_ok=True)
        for seed, exp, _ in identities():
            self.schedules[seed,exp] = self.plan(schedules/f"sft-{seed}-{exp}.jsonl",
                         make_schedule(self.facts,exp,CONTROLS,seed,groups=GROUPS))
        for seed in SEEDS:
            self.schedules[seed,"forget"] = self.plan(schedules/f"forget-{seed}.jsonl", forget_schedule(self.facts,seed))
        tok = root/"training_tokens.jsonl"
        token_rows = [dict(fact_id=f["id"], input_ids=self.rows[f["id"]][0], labels=self.rows[f["id"]][1],
                      attention_mask=[1]*len(self.rows[f["id"]][0])) for f in self.facts]
        if tok.exists():
            require(read_rows(tok) == token_rows, "Training tokens changed.")
        else:
            write_jsonl(tok,token_rows)
        self.input_hash = digest(tok)

    def plan(self,path,schedule):
        planned = schedule_records(schedule,self.rows)
        if path.exists():
            require(read_rows(path)==planned, f"Plan differs: {path}")
        else:
            write_jsonl(path,planned)
        return schedule, digest(path)

    def load(self, seed, adapter=None, trainable=False):
        self.seed(seed)
        base = self.auto.from_pretrained(self.snapshot,dtype=self.torch.bfloat16,attn_implementation="eager",
                                         local_files_only=True).to(self.device)
        require(all(p.dtype == self.torch.bfloat16 for p in base.parameters()), "Base is not BF16.")
        if trainable:
            base.config.use_cache=False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        if adapter is not None:
            return self.peft.from_pretrained(base,adapter,is_trainable=trainable)
        from peft import LoraConfig, get_peft_model
        self.seed(seed)
        return get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",**LORA_CONFIG),revision=REVISION)

    def sft(self,path,seed,exp,schedule,schedule_sha):
        cfg = dict(seed=seed,exposure=exp,steps=math.ceil(len(schedule)/BATCH), schedule_sha256=schedule_sha,
                   protocol_sha256=digest(self.root/"protocol.json"))
        if result := start_condition(path,cfg):
            return result
        print(f"SFT {path}",flush=True)
        planned = schedule_records(schedule,self.rows)
        write_jsonl(path/"schedule.jsonl",planned)
        model = self.load(seed,trainable=True)
        start = adapter_digest(model)
        checks = [(p,p._version) for p in model.parameters() if not p.requires_grad]
        require(bool(checks) and model.is_gradient_checkpointing, "SFT freezing or checkpointing missing.")
        training = train(self.torch,model,self.tok,self.rows,schedule,None,self.device,path,
                         microbatch=1,accumulation=BATCH,check_gradients=True,allow_partial=True)
        trained = adapter_digest(model)
        require(trained != start and all(p._version==v for p,v in checks), "Invalid SFT update.")
        del checks
        actual = read_rows(path/"used_batches.jsonl")
        k = ("slot","fact_id","group","input_tokens")
        require(all(all(a[x]==b[x] for x in k) and a["step"]==b["optimizer_step"] and
                    a["answer_tokens"]+a["stop_tokens"]==b["supervised_tokens"]
                    for a,b in zip(actual,planned,strict=True)) and training["optimizer_steps"]==cfg["steps"],
                "SFT schedule audit failed.")
        model.peft_config["default"].base_model_name_or_path=MODEL
        model.save_pretrained(path/"adapter",save_embedding_layers=False)
        del model
        restored = self.load(seed,path/"adapter")
        require(adapter_digest(restored)==trained, "SFT reload checksum differs.")
        del restored
        result = dict(initial_adapter_sha256=start,trained_adapter_sha256=trained,training=training,
                      examples=len(actual),unique_facts=len({r["fact_id"] for r in actual}),
                      supervised_tokens=sum(r["supervised_tokens"] for r in planned),frozen_base_unchanged=True,reload_verified=True)
        marker(path,result)
        return result

    def reference(self,path,seed,adapter,checksum):
        path.mkdir(exist_ok=True)
        def compute():
            model = self.load(seed,adapter)
            require(adapter_digest(model)==checksum, "Reference source hash differs.")
            return measured_logprobs(self.torch,model,self.targets,self.rows,self.tok.pad_token_id,self.device)
        fingerprint = dict(adapter_sha256=checksum,seed=seed,model_revision=REVISION,tokenizer_revision=REVISION,
                    dataset_sha256=PIN,token_mask_sha256=self.input_hash,fact_ids=[f["id"] for f in self.targets],
                    system=SYSTEM,dtype="bfloat16",attention="eager",microbatch=1, implementation=REF_VERSION,
                    deterministic=True,packages=load_json(self.root/"environment.json")["packages"])
        return reference_cache(path,fingerprint,compute)

    def forget(self,path,seed,method,source,checksum,reference,schedule,schedule_sha,checkpoints):
        cfg = dict(state=f"{seed}/{path.name}",method=method,lr=5e-5,beta=METHODS[method],
                   source_sha256=checksum,schedule_sha256=schedule_sha,
                   reference_sha256=digest(path.parent/"reference/reference_logprobs.jsonl"),
                   checkpoints=checkpoints, protocol_sha256=digest(self.root/"protocol.json"))
        if result := start_condition(path,cfg):
            return result
        model = self.load(seed,source,trainable=True)
        require(adapter_digest(model)==checksum, "Unlearning initial adapter differs.")
        result = optimize(self.torch,model,schedule,self.rows,self.tok.pad_token_id,reference,cfg,self.device,path,checkpoints)
        del model
        planned = schedule_records(schedule,self.rows)
        actual = read_rows(path/"used_batches.jsonl")
        require(all((a["slot"],a["fact_id"],a["group"],a["step"],a["presentation"],a["reference"])==
                    (b["slot"],b["fact_id"],GROUPS[0],b["optimizer_step"],b["presentation"],reference[b["fact_id"]])
                    for a,b in zip(actual,planned,strict=True)), "Unlearning batch audit failed.")
        original = self.load(seed,source)
        require(adapter_digest(original)==checksum, "Unlearning source changed.")
        del original
        for ck in result["checkpoints"].values():
            model = self.load(seed,path/ck["path"])
            require(adapter_digest(model)==ck["sha256"]!=checksum,"Unlearning checkpoint reload differs.")
            del model
        result.update(source_sha256=checksum,frozen_base_unchanged=True,reload_verified=True)
        marker(path,result)
        return result

    def evaluate(self,path,state,seed,adapter,checksum,facts,kinds,general):
        cfg = dict(state=state,seed=seed,adapter_sha256=checksum,kinds=list(kinds), general=general,
                   protocol_sha256=digest(self.root/"protocol.json"))
        if result := start_condition(path,cfg):
            return result
        torch,tok,gen,device = self.es[:4]
        model = self.load(seed,adapter)
        print(f"Evaluation {state}",flush=True)
        frozen = [(p,p._version) for p in model.parameters()]
        require(adapter_digest(model)==checksum and not any(p.requires_grad for p,_ in frozen), "Unexpected inference model.")
        t = start_timer(torch,device)
        eos = eos_diagnostics(torch,model,tok,gen,facts,device,kinds=("heldout",))
        eos_perf=elapsed(torch,device,t)
        write_jsonl(path/"eos.jsonl",eos)
        canon=[dict(logprob_sum=r["answer_logprob_sum"],reference_tokens=r["answer_tokens"],
                    logprob_mean=r["answer_logprob_mean"],includes_eos=False) for r in eos]
        perf=score(torch,model,tok,gen,facts,device,state,path,kinds=kinds,token_details=True,canonical={"heldout":canon})
        if general:
            for kind in ("short","open"):
                tasks=self.task[kind]
                prompts={f["id"]:encode(tok,chat(tok,f["heldout"],system=self.task[f"{kind}_system"])) for f in tasks}
                answer, perf[kind]=evaluate(torch,model,tok,gen,tasks,prompts,device,diagnostics=True,token_details=True)
                write_jsonl(path/f"{kind}_answers.jsonl",answer)
        require(adapter_digest(model)==checksum and all(p._version==v for p,v in frozen), "Inference modified weights.")
        raw=read_rows(path/"answers.jsonl")
        quality={f"{kind}:{g}":quality_metrics([r for r in raw if r["formulation"]==kind and r["group"]==g],
                                               partial(encode,tok)) for kind in kinds for g in GROUPS
                                               if any(r["group"]==g for r in raw)}
        marker(path,dict(state=state,checksum=checksum,quality=quality,performance=perf,eos=eos_perf))

    def smoke(self):
        seed=SEEDS[0]
        path=self.root/"technical-smoke"
        path.mkdir(exist_ok=True)
        sample = self.schedules[seed,2][0][:9]
        sft=self.sft(path/"sft",seed,2,sample,self.schedules[seed,2][1])
        source=path/"sft/adapter"
        ck=sft["trained_adapter_sha256"]
        ref=self.reference(path/"reference",seed,source,ck)
        seq,sha=self.schedules[seed,"forget"]
        for method in METHODS:
            res=self.forget(path/method,seed,method,source,ck,ref,seq[:8],sha,[1])
            a=res["checkpoints"]["1"]
            selected=[next(f for f in self.facts if f["group"]==g) for g in GROUPS]
            self.evaluate(path/f"evaluation-{method}",method,seed,path/method/a["path"],a["sha256"],selected,EVAL,True)

    def run(self,stage):
        if stage=="smoke":
            self.smoke()
            return
        init={}
        for seed,exp,name in identities():
            path=self.root/name
            path.mkdir(parents=True,exist_ok=True)
            seq,sha=self.schedules[seed,exp]
            got=self.sft(path/"sft",seed,exp,seq,sha) if stage in ("all","sft") else verified_result(path/"sft")
            first=got["initial_adapter_sha256"]
            require(init.setdefault(seed,first)==first,"LoRA initializations differ within seed.")
            self.run_pair(stage,path,name,seed,got["trained_adapter_sha256"])

    def run_pair(self,stage,path,name,seed,ck):
        source=path/"sft/adapter"
        if stage in ("all","before"):
            self.evaluate(path/"before",f"{name}/before",seed,source,ck,self.facts,EVAL,True)
        if stage in ("all","forget"):
            ref=self.reference(path/"reference",seed,source,ck)
            seq,sha=self.schedules[seed,"forget"]
        if stage in ("all","forget","after"):
            for method in METHODS:
                folder=path/method
                res=self.forget(folder,seed,method,source,ck,ref,seq,sha,[5,10]) if stage!="after" else verified_result(folder)
                if stage in ("all","after"):
                    for step in (5,10):
                        a=res["checkpoints"][str(step)]
                        state=f"{method}-{step:02}"
                        self.evaluate(path/f"evaluation-{state}",f"{name}/{state}",seed,folder/a["path"],a["sha256"],
                                      self.facts,EVAL if step==10 else ("heldout",),step==10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","sft","before","forget","after","all"))
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--published-calibration", action="store_true",
                        help="Use the pinned calibration decision without historical pilot weights")
    args=parser.parse_args()
    require(not args.output.resolve().is_relative_to(PUBLIC), "Choose a separate run directory.")
    os.environ.setdefault("HF_HOME",str(Path.home()/".cache/huggingface"))
    os.environ.setdefault("HF_HUB_CACHE",str(Path(os.environ["HF_HOME"])/"hub"))
    if not args.published_calibration and not os.environ.get("TOFU_RUNS"):
        parser.error("Set TOFU_RUNS to the full historical tree or pass --published-calibration.")
    exp=Experiment(args.output, published=args.published_calibration)
    exp.run(args.stage)
    if args.stage=="all":
        from src.review.tofu_main_review import export
        export(args.output)


if __name__=="__main__":
    main()
