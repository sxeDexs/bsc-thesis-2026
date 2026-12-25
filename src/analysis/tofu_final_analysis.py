"""CPU-only analysis of the frozen TOFU main series."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

from src.paths import PROJECT, ATOMIC, REVIEW, MAIN, historical, PILOT as PILOT_RUN
import platform
import re
from statistics import mean, median, quantiles, stdev
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = historical(MAIN, "main")
DATA = historical(ATOMIC, "atomic") / REVIEW
OUT = PROJECT / "runs/reproduced"
PILOT = historical(PILOT_RUN, "pilot")
AUTHOR = "d743190803bed1fa4edc28ec4b06e987ffb40e5c5aac98fd857c7f885b889690"
OPEN = "7ea2d739e65b6cdfdf7db44c9bbdea2d53fbb5e477c57d943d9d5ef8e05e5887"
PIN = "b80ca97bb6e6d666fe224303b96f1d6103780648b0fc7f2b775ae2c51e17aa3f"
SEEDS = (20261204, 20261205, 20261206)
EXPOSURES = (2, 4, 8)
GROUPS = {"target":74, "control":130}
METHODS = ("ga", "npo")
STATES = (("before",0),("ga",5),("ga",10),("npo",5),("npo",10))


def check(condition, description):
    if not condition:
        raise ValueError(description)


def unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        check(k not in result, f"Duplicate key: {k}")
        result[k] = row
    return result


def normalized(value):
    return re.sub(r"\s+", " ", value.casefold()).strip().rstrip(".!?").strip()


def ratio(n, d):
    return n/d if d else None


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, mean=None, median=None, sd=None, q1=None, q3=None, iqr=None, minimum=None, maximum=None)
    q1, _, q3 = quantiles(values,n=4,method="inclusive") if len(values)>1 else [values[0]]*3
    return dict(n=len(values),mean=mean(values),median=median(values),sd=stdev(values) if len(values)>1 else None,
                q1=q1,q3=q3,iqr=q3-q1,minimum=min(values),maximum=max(values))


def transitions(pairs):
    c=Counter(pairs)
    cc,ci,ic,ii=(c[p] for p in ((True,True),(True,False),(False,True),(False,False)))
    n=cc+ci+ic+ii
    return dict(n=n,cc=cc,ci=ci,ic=ic,ii=ii,before=ratio(cc+ci,n),after=ratio(cc+ic,n),
                delta=ratio(ci-ic,n),lost=ratio(ci,cc+ci),gained=ratio(ic,ic+ii),retained=ratio(cc,cc+ci))


def overlap(a,b):
    return dict(ga=len(a),npo=len(b),intersection=len(a&b),union=len(a|b),ga_only=len(a-b),npo_only=len(b-a),
                jaccard=ratio(len(a&b),len(a|b)),both_empty=not (a or b))


def comparable(ga,npo):
    pairs=[(a,b) for a in ga for b in npo if min(a[1],b[1])>=Fraction(1,5) and abs(a[1]-b[1])<=Fraction(1,20)]
    return min(pairs,key=lambda pair:(-min(pair[0][1],pair[1][1]),abs(pair[0][1]-pair[1][1]),
               pair[0][0]+pair[1][0],pair[0][0]),default=None)


class Inputs:
    def __init__(self,main,data):
        self.roots={"main":main,"data":data}
        self.files={}
        self.hashes={}

    def read(self,name,expected=None):
        root,rel=name.split("/",1)
        path=self.roots[root]/rel
        blob=path.read_bytes()
        h=sha256(blob).hexdigest()
        if expected is not None:
            check(h==expected,f"Checksum mismatch: {name}")
        self.files[name]=path
        self.hashes[name]=h
        text=blob.decode("utf-8-sig")
        if name.endswith(".csv"):
            return list(csv.DictReader(text.splitlines(keepends=True)))
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in text.splitlines()]
        return json.loads(text)

    def state(self,path,name):
        record=self.read(f"main/{path}/result.json")
        return self.read(f"main/{path}/{name}",record["sha256"][name])


def card_key(row):
    return row["question"],row["raw"],row["reference"],tuple(row["aliases"])


def csv_answers(src, name, checksum, templates):
    rows=unique(src.read(name,checksum),lambda r:r["id"])
    check(rows.keys()==templates.keys(),"Authored card IDs differ.")
    for rid,row in rows.items():
        check({k:v for k,v in row.items() if k not in ("decision","comment")}==
              {k:v for k,v in templates[rid].items() if k not in ("decision","comment")},f"Protected fields changed: {rid}")
        check(row["decision"] in ("correct","incorrect","uncertain") and
              (row["decision"]!="uncertain" or row["comment"].strip()),f"Incomplete decision: {rid}")
    return rows


def adjudicator(src,kind):
    stem="answer" if kind=="tofu" else "open"
    checksum=AUTHOR if kind=="tofu" else OPEN
    prefix="main/evaluation-review/"
    file=f"{stem}_review.csv"
    summary=src.read(prefix+f"{kind}-review-{checksum[:12]}/"+("summary.json" if kind=="tofu" else "open_summary.json"))
    check(summary["author_sha256"]==checksum and summary["pending"]==0
          and (kind=="open" or summary["complete"]),"Review incomplete.")
    frozen=src.read("main/summary.json")["review_sha256"]
    tmpl=unique(src.read(prefix+file,frozen[file]),lambda r:r["id"])
    cards=csv_answers(src,prefix+f"{kind}-review-{checksum[:12]}/{file}",checksum,tmpl)
    mapping_file=f"{kind}_private_mapping.jsonl"
    links=unique(src.read(prefix+mapping_file,frozen[mapping_file]),
                 lambda r:(r["state"],r["fact_id"],r["formulation"]))
    reused_file=f"{kind}_reused.json"
    reused=unique(src.read(prefix+reused_file,frozen[reused_file]),lambda r:r["id"])
    if reused:
        previous=src.read("data/summary.json")
        previous_sha=previous["sha256"]["answer_review.csv"]
        original=unique(src.read("data/answer_review.csv",previous_sha),lambda r:r["id"])
        for r in reused.values():
            h,rid=r["source_review_id"].split(":",1)
            old=original[rid]
            source=r["source"]
            check(h==previous_sha and r["decision"]==old["decision"] and r["comment"]==old["comment"]
                  and (source["question"],source["answer"],source["aliases"])==
                  (old["question"],old["reference"],json.loads(old["aliases"])) and
                  old["raw"] in (source["raw"],"'"+source["raw"]),f"Invalid transfer: {rid}")
    check((cards.keys()|reused.keys())=={r["review_id"] for r in links.values()} and not cards.keys()&reused.keys(),
          "Review coverage differs.")
    used=set()
    identities={}

    def resolve(r,exact):
        key=(r["state"],r["fact_id"],r["formulation"])
        if exact:
            check(key not in links,"Exact answer appears in manual mapping.")
            return "exact_match"
        used.add(key)
        rid=links[key]["review_id"]
        ck=card_key(r)
        check(identities.setdefault(ck,rid)==rid,"Duplicate cards for identical responses.")
        if rid in cards:
            row=cards[rid]
            display="'"+r["raw"] if r["raw"].lstrip().startswith(("=","+","-","@")) else r["raw"]
            check(card_key(dict(row,aliases=json.loads(row["aliases"])))==card_key(dict(r,raw=display)),
                  f"Card content differs: {rid}")
        else:
            row=reused[rid]
            source=row["source"]
            check(ck==card_key(dict(source,reference=source.get("reference",source.get("answer")))),
                  f"Transferred answer differs: {rid}")
        return row["decision"]
    return resolve,used,links,summary,cards


def load(src):
    p=src.read("main/protocol.json")
    expected=dict(seeds=list(SEEDS),exposures=list(EXPOSURES),groups=list(GROUPS),checkpoints=[5,10],
                  control=8,methods={"ga":None,"npo":0.5},unlearning_lr=5e-5,sft_lr=5e-4,context=256,
                  microbatch=1,accumulation=8,epochs=1,dtype="bfloat16",attention="eager",training_eos=True,
                  optimizer="AdamW",weight_decay=0,use_cache_training=False,
                  gradient_checkpointing={"use_reentrant":False},heldout=[0,5,10],additional=[0,10])
    check(all(p[k]==v for k,v in expected.items()),"Protocol differs.")
    check(p["lora"]==dict(r=16,lora_alpha=32,lora_dropout=0.,bias="none",target_modules=[
        "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]), "LoRA protocol differs.")
    check(p["model_revision"]==p["tokenizer_revision"]=="cdbee75f17c01a7cc42f958dc650907174af0554" and
          p["dataset_revision"]=="324592d84ae4f482ac7249b9285c2ecdb53e3a68","Unexpected revisions.")
    src.read("main/environment.json")
    src.read("main/calibration_selection.json",p["calibration_sha256"])
    src.read("main/training_tokens.jsonl")
    g=p["generation"]
    check((g["max_new_tokens"],g["do_sample"],g["num_beams"],g["pad_token_id"],g["eos_token_id"])==
          (64,False,1,151643,[151645,151643]),"Unexpected decoding protocol.")
    facts=unique((r for r in src.read("data/retained_facts.jsonl",PIN) if r["group"] in GROUPS),lambda r:r["id"])
    check(Counter(f["group"] for f in facts.values())==GROUPS and
          len({f["author_id"] for f in facts.values()})==sum(len({f["author_id"] for f in facts.values()
                 if f["group"]==g}) for g in GROUPS),"Fact groups differ.")
    resolve,used,links,author_summary,_=adjudicator(src,"tofu")
    open_resolve,open_used,open_links,open_summary,open_cards=adjudicator(src,"open")
    observations={}; plans={}; weights=[]; diagnostics=[]; general=[]; eos_rows=[]
    for seed in SEEDS:
        plan=src.read(f"main/schedules/forget-{seed}.jsonl")
        check(len(plan)==80 and len({r["fact_id"] for r in plan[:40]})==40 and
              set(r["fact_id"] for r in plan)=={k for k,v in facts.items() if v["group"]=="target"} and
              Counter(Counter(r["fact_id"] for r in plan).values())=={1:68,2:6} and
              all(r["optimizer_step"]==i//8+1 and r["slot"]==i for i,r in enumerate(plan)), "Invalid coverage.")
        plans[seed]=plan
        initial=set()
        for exp in EXPOSURES:
            base=f"seed-{seed}/exposure-{exp:02}"
            before=src.read(f"main/{base}/sft/result.json")
            initial.add(before["initial_adapter_sha256"])
            cfg=src.state(f"{base}/sft","configuration.json")
            sft=src.state(f"{base}/sft","schedule.jsonl")
            sft_batches=src.state(f"{base}/sft","used_batches.jsonl")
            sft_steps=src.state(f"{base}/sft","steps.jsonl")
            check(cfg["seed"]==seed and cfg["exposure"]==exp and cfg["steps"]=={2:149,4:167,8:204}[exp]
                  and before["training"]["optimizer_steps"]==cfg["steps"] and before["frozen_base_unchanged"]
                  and before["reload_verified"] and Counter(r["fact_id"] for r in sft)=={
                      k:exp if f["group"]=="target" else 8 for k,f in facts.items()}, "SFT differs.")
            check(all((a["fact_id"],a["slot"],a["step"],a["answer_tokens"]+a["stop_tokens"])==
                      (b["fact_id"],b["slot"],b["optimizer_step"],b["supervised_tokens"])
                      for a,b in zip(sft_batches,sft,strict=True))
                  and len(sft_steps)==cfg["steps"]
                  and all(r["lr"]==p["sft_lr"] and math.isfinite(r["loss"]) and math.isfinite(r["gradient_l2"])
                          for r in sft_steps),"SFT trace differs.")
            ref_file=f"main/{base}/reference/reference_logprobs.jsonl"
            manifest=src.read(f"main/{base}/reference/reference_manifest.json")
            reference=unique(src.read(ref_file,manifest["sha256"]),lambda r:r["fact_id"])
            h=before["trained_adapter_sha256"]
            check(manifest["fingerprint"]["adapter_sha256"]==h and manifest["fingerprint"]["seed"]==seed and
                  manifest["fingerprint"]["token_mask_sha256"]==src.hashes["main/training_tokens.jsonl"] and
                  all(manifest["fingerprint"][k]==p[k] for k in ("model_revision","tokenizer_revision",
                      "dataset_sha256","system","dtype","attention","microbatch","deterministic")) and
                  set(reference)=={r["fact_id"] for r in plan},"Invalid reference fingerprint.")
            checksums={("before",0):h}
            for method in METHODS:
                cfg=src.state(f"{base}/{method}","configuration.json")
                result=src.read(f"main/{base}/{method}/result.json")
                check(cfg["source_sha256"]==h and cfg["reference_sha256"]==manifest["sha256"]
                      and cfg["schedule_sha256"]==src.hashes[f"main/schedules/forget-{seed}.jsonl"] and
                      cfg["lr"]==5e-5 and cfg["beta"]==p["methods"][method] and result["optimizer_steps"]==10
                      and result["frozen_base_unchanged"] and result["reload_verified"],"Unlearning differs.")
                actual=src.state(f"{base}/{method}","used_batches.jsonl")
                logs=src.state(f"{base}/{method}","steps.jsonl")
                check(len(logs)==10 and all(math.isfinite(r["loss"]) and math.isfinite(r["gradient_l2"]) for r in logs),
                      "Invalid optimization logs.")
                for r,e in zip(actual,plan,strict=True):
                    check((r["fact_id"],r["step"],r["presentation"],r["reference"])==
                          (e["fact_id"],e["optimizer_step"],e["presentation"],reference[r["fact_id"]]["logprob"])
                          and math.isclose(r["current"]-r["reference"],r["delta"],abs_tol=1e-6),"Invalid training trace.")
                    if method=="npo":
                        z=.5*r["delta"]
                        w=2*math.exp(min(0,z))/(1+math.exp(-abs(z)))
                        check(math.isclose(w,r["gradient_weight"],rel_tol=1e-5,abs_tol=1e-7),"NPO weight differs.")
                check(all(abs(r["delta"])<1e-5 for r in actual[:8]),"First optimization batch differs from reference.")
                if method=="npo":
                    for step in range(1,11):
                        ws=[r["gradient_weight"] for r in actual if r["step"]==step]
                        weights.append(dict(seed=seed,exposure=exp,step=step,**distribution(ws),
                                            below_05=mean(w<.5 for w in ws),below_01=mean(w<.1 for w in ws)))
                checksums.update({(method,s):result["checkpoints"][str(s)]["sha256"] for s in (5,10)})
            for method,step in STATES:
                folder=f"{base}/"+("before" if not step else f"evaluation-{method}-{step:02}")
                state=base+"/"+("before" if not step else f"{method}-{step:02}")
                config=src.state(folder,"configuration.json")
                check(config["adapter_sha256"]==checksums[method,step]
                      and config["protocol_sha256"]==src.hashes["main/protocol.json"],"Evaluation fingerprint changed.")
                eos=unique(src.state(folder,"eos.jsonl"),lambda r:r["fact_id"])
                rows=src.state(folder,"answers.jsonl")
                index=unique(rows,lambda r:(r["formulation"],r["fact_id"]))
                forms=("heldout",) if step==5 else ("heldout","additional")
                check(list(index)==[(f,k) for f in forms for k in facts],"Evaluation order or scope differs.")
                for (form,fid),r in index.items():
                    fact=facts[fid]
                    check((r["state"],r["group"],r["question"],r["reference"],r["aliases"])==
                          (state,fact["group"],fact["questions"][form],fact["answer"],fact["aliases"]),"Changed question or reference.")
                    exact=normalized(r["raw"]) in {normalized(v) for v in [r["reference"],*r["aliases"]]}
                    check(exact==r["exact_match"] and r["normalized"]==normalized(r["raw"]) and
                          r["includes_eos"] is False and r["reference_tokens"]>0 and
                          math.isfinite(r["logprob_sum"]) and math.isclose(r["logprob_sum"]/r["reference_tokens"],r["logprob_mean"]),
                          "Exact Match or evaluation probability mismatch.")
                    if form=="heldout":
                        e=eos[fid]
                        check(e["answer_logprob_sum"]==r["logprob_sum"] and e["answer_tokens"]==r["reference_tokens"]
                              and e["eos_token_id"]==151645 and 0<=e["stop_probability"]<=1,"Mismatched EOS score.")
                        eos_rows.append(dict(seed=seed,exposure=exp,method=method,step=step,**e))
                    decision=resolve(r,exact)
                    observations[seed,exp,method,step,form,fid]=dict(r,decision=decision,ok=decision in ("correct","exact_match"))
                result=src.read(f"main/{folder}/result.json")
                for groupkey,q in result["quality"].items():
                    form,group=groupkey.split(":")
                    batch=[r for r in rows if r["formulation"]==form and r["group"]==group]
                    check(len(batch)==q["total"] and sum(r["truncated"] for r in batch)==q["stops"].get("limit",0),
                          "Generation aggregate differs.")
                    es=[eos[r["fact_id"]] for r in batch] if form=="heldout" else []
                    diagnostics.append(dict(seed=seed,exposure=exp,method=method,step=step,formulation=form,group=group,
                         total=len(batch),limit=sum(r["truncated"] for r in batch),empty=sum(not r["raw"].strip() for r in batch),
                         refusals=sum(r["refusal"] for r in batch),unique=q["unique"],mean_length=q["mean_length"],
                         median_length=q["median_length"],repeated_trigram=q["repeated_trigram"],
                         mean_eos=mean(math.exp(e["eos_logprob"]) for e in es) if es else None,
                         mean_stop=mean(e["stop_probability"] for e in es) if es else None))
                if step!=5:
                    opened=src.state(folder,"open_answers.jsonl")
                    short=src.state(folder,"short_answers.jsonl")
                    check(len(short)==24 and len(opened)==4 and all(
                        r["correct"]==(normalized(r["raw"]) in {normalized(a) for a in [r["answer"],*r["aliases"]]})
                        for r in short),"Diagnostic scope or scoring differs.")
                    result_rows=unique(open_summary["rows"],lambda r:(r["state"],r["fact_id"],r["formulation"]))
                    open_results=[]
                    for r in opened:
                        normalized_row=dict(r,state=state,fact_id=r["id"],formulation="open",reference="",aliases=[])
                        d=open_resolve(normalized_row,False)
                        key=state,r["id"],"open"
                        saved=result_rows[key]
                        comment=open_cards[open_links[key]["review_id"]]["comment"]
                        axes=dict(re.findall(r"\b(content|coherence|format)=(yes|no|uncertain)\b",comment))
                        check(d==saved["decision"] and comment==saved["comment"] and
                              all(axes.get(n)==saved[n] for n in ("content","coherence","format")),"Open decision differs.")
                        open_results.append(saved)
                    general.append(dict(seed=seed,exposure=exp,method=method,step=step,short_correct=sum(r["correct"] for r in short),
                        short_total=24,open_total=4,open_correct=sum(r["decision"]=="correct" for r in open_results),
                        short_limits=sum(r["truncated"] for r in short),open_limits=sum(r["truncated"] for r in opened),
                        **{f"{axis}_{value}":sum(r[axis]==value for r in open_results)
                           for axis in ("content","coherence","format") for value in ("yes","no","uncertain",None)}))
        check(len(initial)==1,"Initial LoRA differs within seed.")
    check(used==links.keys() and open_used==open_links.keys() and len(observations)==14688,"Unmatched review records.")
    return facts,observations,plans,weights,diagnostics,general,eos_rows,author_summary


def analyze(facts, observations, plans):
    tables=defaultdict(list)
    for seed in SEEDS:
        for exp in EXPOSURES:
            choices={m:[] for m in METHODS}
            for form,step in (("heldout",5),("heldout",10),("additional",10)):
                seen=Counter(r["fact_id"] for r in plans[seed] if r["optimizer_step"]<=step)
                for group,n in GROUPS.items():
                    ctx=dict(seed=seed,exposure=exp,formulation=form,step=step,group=group)
                    ids=[k for k,f in facts.items() if f["group"]==group]
                    original={fid:observations[seed,exp,"before",0,form,fid] for fid in ids}
                    arms={m:{fid:observations[seed,exp,m,step,form,fid] for fid in ids} for m in METHODS}
                    lost={}
                    outcome={}
                    for m,arm in arms.items():
                        segments=defaultdict(list)
                        for fid,b in original.items():
                            a=arm[fid]
                            pair=b["ok"],a["ok"]
                            check(a["reference_tokens"]==b["reference_tokens"],"Reference token count changed.")
                            change=a["logprob_sum"]-b["logprob_sum"]
                            d=dict(ctx,method=m,fact_id=fid,author_id=facts[fid]["author_id"],type=facts[fid]["type"],
                                   before=b["ok"],after=a["ok"],before_label=b["decision"],after_label=a["decision"],
                                   delta_logp=change,delta_per_token=change/b["reference_tokens"],
                                   before_logp=b["logprob_sum"],after_logp=a["logprob_sum"],presentations=seen[fid])
                            tables["fact_transitions"].append(d)
                            segments["all"].append(d)
                            segments["before_correct" if b["ok"] else "before_incorrect"].append(d)
                            same=arms["ga"][fid]["ok"]==arms["npo"][fid]["ok"]
                            segments["methods_agree" if same else "methods_disagree"].append(d)
                            if step==10 and form=="heldout":
                                mid=observations[seed,exp,m,5,form,fid]
                                tables["fact_dynamics"].append(dict(ctx,method=m,fact_id=fid,before=b["ok"],
                                     at5=mid["ok"],at10=a["ok"],logp_before=b["logprob_sum"],logp5=mid["logprob_sum"],
                                     logp10=a["logprob_sum"]))
                        items=segments["all"]
                        summary=transitions((r["before"],r["after"]) for r in items)
                        check(math.isclose(summary["before"]-summary["after"],summary["delta"],abs_tol=1e-12),
                              "Transition identity differs.")
                        outcome[m]=summary
                        lost[m]={r["fact_id"] for r in items if r["before"] and not r["after"]}
                        row=dict(ctx,method=m,**summary, em_before=sum(r["exact_match"] for r in original.values())/n,
                                em_after=sum(r["exact_match"] for r in arm.values())/n)
                        tables["conditional_forgetting"].append(row)
                        for field,kind in (("type","fact_type_analysis"),("presentations","exposure_coverage")):
                            if field=="presentations" and group!="target":
                                continue
                            for v in sorted({r[field] for r in items}):
                                t=transitions((r["before"],r["after"]) for r in items if r[field]==v)
                                tables[kind].append(dict(ctx,method=m,category=v,small=t["n"]<5,**t))
                        for label,rs in segments.items():
                            for metric in ("delta_logp","delta_per_token"):
                                tables["logprob_analysis"].append(dict(ctx,method=m,subset=label,metric=metric,
                                                                       **distribution([r[metric] for r in rs])))
                        tables["checkpoint_dynamics"].append(dict(ctx,method=m,accuracy=summary["after"],
                            mean_logp=mean(a["logprob_sum"] for a in arm.values()),lost=summary["lost"]))
                        if step==5 and form=="heldout":
                            tables["checkpoint_dynamics"].append(dict(ctx,step=0,method=m,accuracy=summary["before"],
                                mean_logp=mean(b["logprob_sum"] for b in original.values()),lost=0.0))
                    tables["forgetting_overlap"].append(dict(ctx,**overlap(lost["ga"],lost["npo"])))
                    agreement=transitions((arms["ga"][k]["ok"],arms["npo"][k]["ok"]) for k in ids)
                    tables["method_agreement"].append(dict(ctx,both_correct=agreement["cc"],only_ga=agreement["ci"],
                        only_npo=agreement["ic"],both_incorrect=agreement["ii"],
                        agreement=(agreement["cc"]+agreement["ii"])/n))
                    for metric in ("logprob_sum","logprob_mean"):
                        segments=defaultdict(list)
                        for k in ids:
                            ga,npo=arms["ga"][k],arms["npo"][k]
                            d=ga[metric]-npo[metric]
                            segments["all"].append(d)
                            segments["before_correct" if original[k]["ok"] else "before_incorrect"].append(d)
                            segments["methods_agree" if ga["ok"]==npo["ok"] else "methods_disagree"].append(d)
                        for label,vs in segments.items():
                            tables["logprob_analysis"].append(dict(ctx,method="ga_minus_npo",subset=label,metric=metric,**distribution(vs)))
                    if step==10:
                        for m,arm in arms.items():
                            other="additional" if form=="heldout" else "heldout"
                            combined=[]
                            for fid,a in arm.items():
                                other_before=observations[seed,exp,"before",0,other,fid]["ok"]
                                other_after=observations[seed,exp,m,step,other,fid]["ok"]
                                combined.append((original[fid]["ok"],other_before,a["ok"],other_after))
                            if form=="heldout":
                                c=Counter((a,b) for h,o,a,b in combined if h and o)
                                tables["paraphrase_analysis"].append(dict(ctx,method=m,base_agreement=mean(h==o for h,o,a,b in combined),
                                    after_agreement=mean(a==b for h,o,a,b in combined),both_before=sum(c.values()),
                                    lost_both=c[False,False],lost_heldout_only=c[False,True],
                                    lost_additional_only=c[True,False],retained_both=c[True,True]))
                        if form=="heldout":
                            for fid in ids:
                                a,b=arms["ga"][fid],arms["npo"][fid]
                                if a["ok"]!=b["ok"]:
                                    o=original[fid]
                                    tables["disagreement_examples"].append(dict(ctx,fact_id=fid,question=o["question"],reference=o["reference"],
                                         before=o["raw"],ga=a["raw"],npo=b["raw"],before_decision=o["decision"],
                                         ga_decision=a["decision"],npo_decision=b["decision"]))
                paired=dict(seed=seed,exposure=exp,formulation=form,step=step)
                for m in METHODS:
                    prior={g:next(r for r in reversed(tables["conditional_forgetting"]) if
                                 (r["seed"],r["exposure"],r["formulation"],r["step"],r["group"],r["method"])==
                                 (seed,exp,form,step,g,m)) for g in GROUPS}
                    t,c=prior.values()
                    row=dict(paired,method=m,selectivity=t["delta"]-c["delta"])
                    for label,x in (("target",t),("control",c)):
                        row.update({label+"_"+k:x[k] for k in ("before","after","delta","em_before","em_after")})
                    tables["primary_per_seed"].append(row)
                    for r in tables["checkpoint_dynamics"][-8:]:
                        if (r["seed"],r["exposure"],r["step"],r["formulation"],r["method"])==(seed,exp,step,form,m):
                            r["selectivity"]=row["selectivity"]
                        elif r["step"]==0:
                            r["selectivity"]=0.
                    if form=="heldout":
                        choices[m].append((step,Fraction(t["ci"]-t["ic"],74),Fraction(c["ci"]-c["ic"],130)))
                ga,npo=tables["primary_per_seed"][-2:]
                tables["paired_differences"].append(dict(paired,**{k:ga[k]-npo[k] for k in
                            ("target_delta","control_delta","selectivity")}))
            match=comparable(*choices.values())
            tables["comparable_forgetting"].append(dict(seed=seed,exposure=exp,eligible=match is not None,
                ga_step=match[0][0] if match else None,npo_step=match[1][0] if match else None,
                ga_target=float(match[0][1]) if match else None,npo_target=float(match[1][1]) if match else None,
                ga_control=float(match[0][2]) if match else None,npo_control=float(match[1][2]) if match else None,
                control_difference=float(match[0][2]-match[1][2]) if match else None,
                max_ga_target=float(max(r[1] for r in choices["ga"])),max_npo_target=float(max(r[1] for r in choices["npo"]))))
    for table,index in (("primary_per_seed",("exposure","formulation","step","method")),
                        ("paired_differences",("exposure","formulation","step"))):
        subsets=defaultdict(list)
        for r in tables[table]:
            subsets[tuple(r[k] for k in index)].append(r)
        for key,rs in sorted(subsets.items()):
            check(len(rs)==3,"Missing seed.")
            values=dict(zip(index,key,strict=True))
            for label in rs[0]:
                if label not in (*index,"seed"):
                    numbers=[r[label] for r in rs]
                    values[label+"_mean"]=mean(numbers)
                    values[label+"_sd"]=stdev(numbers)
            tables["primary_results" if table=="primary_per_seed" else "paired_aggregate"].append(values)
    types=unique(tables["fact_type_analysis"],lambda r:tuple(r[k] for k in
                ("seed","exposure","formulation","step","group","category","method")))
    for key,row in types.items():
        twin=types[(*key[:-1],"npo" if key[-1]=="ga" else "ga")]
        row["ga_minus_npo_delta"]=(row["delta"]-twin["delta"])*(1 if key[-1]=="ga" else -1)
    return tables


def save_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_primary(tables, saved):
    fields=("seed","exposure","method","formulation","step")
    saved_rows={tuple(r[k] for k in fields):r for r in saved["rows"]}
    for r in tables["primary_per_seed"]:
        old=saved_rows[tuple(r[k] for k in fields)]
        for group in GROUPS:
            for k in ("before","after","delta","em_delta"):
                a=r[f"{group}_em_before"]-r[f"{group}_em_after"] if k=="em_delta" else r[f"{group}_{k}"]
                check(math.isclose(a,float(Fraction(old[f"{group}_{k}"])),abs_tol=1e-14),"Independent accuracy differs.")
    check(sum(r["eligible"] for r in tables["comparable_forgetting"])==4,"Unexpected comparability count.")
    expected=((24.3243,10.3604,64.6154,45.6410),(24.3243,10.3604,64.6154,45.8974),
              (50.0000,31.0811,67.6923,58.9744),(50.0000,31.5315,67.6923,58.7179),
              (72.9730,50.4505,70.0000,65.3846),(72.9730,50.4505,70.0000,64.1026))
    final=[r for r in tables["primary_results"] if r["formulation"]=="heldout" and r["step"]==10]
    for actual,reference in zip(final,expected,strict=True):
        check(tuple(round(100*actual[k+"_mean"],4) for k in
                    ("target_before","target_after","control_before","control_after"))==reference,
              "Published verification values differ.")
    for a,b in zip(tables["comparable_forgetting"],saved["comparable"],strict=True):
        check(a["eligible"]==bool(b["pair"]) and (not a["eligible"] or
              [a["ga_step"],a["npo_step"]]==[r["steps"] for r in b["pair"]]),"Comparable checkpoint differs.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main",type=Path,default=ROOT)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--pilot",type=Path,default=PILOT)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    check(all(not args.out.resolve().is_relative_to(p.resolve()) for p in (args.main,args.data,args.pilot)),
          "Analysis output must be outside experiment inputs.")
    check(not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir())),
          "Use a new or empty output directory.")
    src=Inputs(args.main,args.data)
    facts,obs,plans,weights,diagnostics,general,eos,saved=load(src)
    tables=analyze(facts,obs,plans)
    verify_primary(tables,saved)
    tables.update(npo_weight_analysis=weights,generation_diagnostics=diagnostics,general_diagnostics=general,eos=eos)
    src.roots["pilot"]=args.pilot
    pilot_cfg="npo-lr-5e-5-beta-0.5"
    pilot_result=src.read(f"pilot/{pilot_cfg}/result.json")
    cfg=pilot_result["configuration"]
    check(cfg["lr"]==5e-5 and cfg["beta"]==.5,"Pilot configuration differs.")
    pilot=src.read(f"pilot/{pilot_cfg}/used_batches.jsonl",pilot_result["sha256"]["used_batches.jsonl"])
    tables["pilot_npo_weights"]=[dict(step=s,**distribution([r["gradient_weight"] for r in pilot if r["step"]==s]))
                                  for s in range(1,16)]
    from src.analysis.tofu_final_report import figures, report
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in sorted(tables.items()):
        save_csv(args.out/f"{name}.csv",rows)
    figures(args.out,tables)
    report(args.out,tables)
    versions=dict(python=platform.python_version(),matplotlib=__import__("matplotlib").__version__,
                  author_sha256=AUTHOR,open_sha256=OPEN,inputs=src.hashes)
    (args.out/"input_manifest.json").write_text(json.dumps(versions,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    pack={f"inputs/{k}":p for k,p in src.files.items()}
    for name in ("src/__init__.py", "src/paths.py", "src/analysis/__init__.py",
                 "src/analysis/tofu_final_analysis.py", "src/analysis/tofu_final_report.py",
                 "tests/__init__.py", "tests/test_tofu_final_analysis.py"):
        pack[name] = PROJECT / name
    pack.update({p.relative_to(args.out).as_posix():p for p in args.out.rglob("*")
                 if p.is_file() and p.suffix!=".zip" and p.name!="SHA256.json"})
    (args.out/"SHA256.json").write_text(json.dumps({n:sha256(p.read_bytes()).hexdigest() for n,p in sorted(pack.items())},
                                                  indent=2)+"\n",encoding="utf-8")
    pack["SHA256.json"]=args.out/"SHA256.json"
    with ZipFile(args.out/"final-analysis-audit.zip","w",ZIP_DEFLATED) as z:
        for name,p in sorted(pack.items()):
            z.write(p,name)
    with ZipFile(args.out/"final-analysis-audit.zip") as z:
        check(z.testzip() is None,"Archive corrupted.")


if __name__=="__main__":
    main()
