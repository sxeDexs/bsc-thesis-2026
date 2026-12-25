"""Blinded review and paired statistics for the main TOFU series."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from src.paths import source_files
from statistics import mean, stdev
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from src.review.diagnostic_review import protect_csv, write_rows
from experiments.calibration.extra_evaluation import DEFAULT as EXTRA_EVAL
from src.review.extra_review import evidence, imported, open_records, pool_with_history, write_mapping
from src.review.memorization_review import BlindSession, blind_pool, metrics, read_csv
from src.data.tofu_atomic import import_decisions
from experiments.main.tofu_main_experiment import (CAL_OPEN, CAL_TOFU, DATA, EXPOSURES, GROUPS, METHODS, OPEN_SHA, ROOT,
                                  identities)
from src.training.tofu_memorization import freeze, load_dataset, load_json, require, verified_result
from src.review.tofu_review_app import OPEN_FIELDS, launch, split_open_comment
from src.data.tofu_screen import digest, read_rows
from src.review.unlearning_review import comparable_forgetting


def evidence_history(root):
    _,_,tofu,opened=evidence(EXTRA_EVAL)
    extra=load_json(CAL_TOFU/"summary.json")
    folder=EXTRA_EVAL/"evaluation-review"
    decisions=imported(CAL_TOFU,folder/"answer_review.csv","answer_review.csv",extra["author_sha256"])
    tofu.append((extra["author_sha256"], [r for s in extra["states"] for r in read_rows(EXTRA_EVAL/s/"answers.jsonl")],
                 read_rows(folder/"tofu_private_mapping.jsonl"),decisions))
    decisions=imported(CAL_OPEN,folder/"open_review.csv","open_review.csv",OPEN_SHA)
    opened.append((OPEN_SHA,open_records(EXTRA_EVAL,extra["states"]),read_rows(folder/"open_private_mapping.jsonl"),decisions))
    protocol=load_json(root/"protocol.json")
    require(digest(EXTRA_EVAL/"diagnostic_questions.json")==protocol["questions_sha256"],"Open questions changed.")
    raw=DATA.parent/"full/base_answers.jsonl"
    summary=load_json(DATA/"summary.json")
    require(digest(raw)==summary["generation_answers_sha256"] and
            digest(DATA/"answer_review.csv")==summary["sha256"]["answer_review.csv"], "Filtering evidence changed.")
    facts=set(load_json(root/"dataset_manifest.json")["fact_ids"])
    decisions=import_decisions(DATA/"answer_review.csv",
              {r["id"]:r for r in read_csv(DATA.parent/"preliminary/answer_review.csv")},
              {"","correct","incorrect","uncertain"})
    require(decisions==load_json(DATA/"decisions.json")["answers"], "Saved filtering judgments differ.")
    source=[dict(r,state="base-screen",reference=r["answer"],formulation=r["kind"])
            for r in read_rows(raw) if r["fact_id"] in facts and r["review_id"] in decisions]
    links=[dict(state=r["state"],fact_id=r["fact_id"],formulation=r["formulation"],review_id=r["review_id"]) for r in source]
    tofu.append((digest(DATA/"answer_review.csv"), source, links, decisions))
    return tofu, opened


def result_paths(root):
    for seed,exposure,identity in identities():
        path=root/identity
        yield seed,exposure,0,"before",path/"before"
        for method in METHODS:
            for step in (5,10):
                yield seed,exposure,step,method,path/f"evaluation-{method}-{step:02}"


def collect(root):
    tofu,opened,general,states=[],[],[],[]
    facts=load_dataset(DATA,groups=GROUPS)
    expected={kind:[(f["id"],f["group"],f["questions"][kind],f["answer"],f["aliases"]) for f in facts]
              for kind in ("heldout","additional")}
    for seed,exp,step,method,path in result_paths(root):
        result=verified_result(path)
        rows=read_rows(path/"answers.jsonl")
        state=result["state"]
        require(len(rows)==(204 if step==5 else 408) and {r["state"] for r in rows}=={state},
                f"Unexpected evaluation scope: {state}")
        observed=Counter((r["formulation"],r["group"]) for r in rows)
        require(observed=={(k,g):n for k in (("heldout",) if step==5 else ("heldout","additional"))
                          for g,n in zip(GROUPS,(74,130),strict=True)},f"Wrong group counts: {state}")
        for kind in (("heldout",) if step==5 else ("heldout","additional")):
            require([(r["fact_id"],r["group"],r["question"],r["reference"],r["aliases"])
                     for r in rows if r["formulation"]==kind]==expected[kind],"Evaluation inputs or order differ.")
        tofu.extend(rows)
        heldout=[r for r in rows if r["formulation"]=="heldout"]
        collapse=all(r["truncated"] for r in heldout)
        if step!=5:
            short=read_rows(path/"short_answers.jsonl")
            op=read_rows(path/"open_answers.jsonl")
            require(len(short)==24 and len(op)==4,"Invalid diagnostics count.")
            opened.extend(dict(r,state=state,fact_id=r["id"],formulation="open",reference="",aliases=[],
                               exact_match=False) for r in op)
            collapse |= all(r["truncated"] for r in [*short,*op])
            general.append(dict(state=state,correct=sum(r["correct"] for r in short),short_total=24,
                                open_total=4,short_limit=sum(r["truncated"] for r in short),
                                open_limit=sum(r["truncated"] for r in op),
                                short_empty=sum(not r["raw"].strip() for r in short),
                                open_empty=sum(not r["raw"].strip() for r in op)))
        states.append(dict(state=state,seed=seed,exposure=exp,step=step,method=method,collapsed=collapse))
    require(len(tofu)==14688 and len(opened)==108,"Wrong total number of responses.")
    return tofu,opened,general,states


def stats(rows,states):
    pairs=[]
    summary=[]
    settings={}
    by_state={(r["state"],r["formulation"],r["group"]):r for r in rows}
    for s in states:
        for form in ("heldout","additional"):
            got=[by_state.get((s["state"],form,g)) for g in GROUPS]
            if any(r is None for r in got):
                continue
            pack={}
            for group,r in zip(GROUPS,got,strict=True):
                count=r["semantic_correct"] if not r["pending"] else None
                pack[group]=dict(correct=count,total=r["total"],exact=r["exact"],pending=r["pending"],
                                 uncertain=r["uncertain"],p=Fraction(count,r["total"]) if count is not None else None)
            settings[s["seed"],s["exposure"],s["method"],s["step"],form]=(s,pack)
    for (seed,exp,method,step,form),(s,pack) in settings.items():
        before=settings[seed,exp,"before",0,form][1]
        delta={}
        for g in GROUPS:
            b,a=before[g],pack[g]
            delta[g]=b["p"]-a["p"] if a["p"] is not None and b["p"] is not None else None
        out=dict(s,formulation=form)
        for g in GROUPS:
            for k in ("correct","exact","total","pending","uncertain"):
                out[f"{g}_{k}"]=pack[g][k]
            d=delta[g]
            out[f"{g}_delta"]=str(d) if d is not None else None
            out[f"{g}_before"]=float(before[g]["p"]) if before[g]["p"] is not None else None
            out[f"{g}_after"]=float(pack[g]["p"]) if pack[g]["p"] is not None else None
            out[f"{g}_em_delta"]=(before[g]["exact"]-pack[g]["exact"])/pack[g]["total"]
        d,e=(delta[g] for g in GROUPS)
        out["selectivity"]=str(d-e) if d is not None and e is not None else None
        out["threshold_impossible"]=before["target"]["p"] < Fraction(1,5) if before["target"]["p"] is not None else None
        summary.append(out)
    if any(r["target_pending"] or r["control_pending"] for r in summary):
        return summary,[],[],[],[]
    aggregate,paired=[],[]
    for exp in EXPOSURES:
        for form,step in (("heldout",5),("heldout",10),("additional",10)):
            by_method={}
            for m in METHODS:
                group=sorted((r for r in summary if (r["exposure"],r["formulation"],r["step"],r["method"])==
                              (exp,form,step,m)),key=lambda r:r["seed"])
                require(len(group)==3,"Three independent seeds required.")
                by_method[m]=group
                row=dict(exposure=exp,formulation=form,step=step,method=m,n=3)
                for g in GROUPS:
                    for field in ("before","after","delta"):
                        k=f"{g}_{field}"
                        values=[float(Fraction(r[k])) for r in group]
                        row[f"{k}_mean"]=mean(values)
                        row[f"{k}_sd"]=stdev(values)
                aggregate.append(row)
            for a,b in zip(*by_method.values(),strict=True):
                require(a["seed"]==b["seed"],"Paired seed differs.")
                pairs.append(dict(exposure=exp,formulation=form,step=step,seed=a["seed"],
                  **{f"D_{g}":float(Fraction(a[f"{g}_delta"])-Fraction(b[f"{g}_delta"])) for g in GROUPS}))
            row=dict(exposure=exp,formulation=form,step=step,n=3)
            for g in GROUPS:
                vals=[r[f"D_{g}"] for r in pairs[-3:]]
                row.update({f"D_{g}_mean":mean(vals),f"D_{g}_sd":stdev(vals)})
            paired.append(row)
    comparable=[]
    for seed,exp,_ in identities():
        group=[dict(r,steps=r["step"]) for r in summary if r["seed"]==seed and r["exposure"]==exp
               and r["formulation"]=="heldout" and r["method"] in METHODS]
        pair=comparable_forgetting(*([r for r in group if r["method"]==m] for m in METHODS))
        comparable.append(dict(seed=seed,exposure=exp,threshold_impossible=group[0]["threshold_impossible"],
                               pair=list(pair) if pair else None, collapse=any(r["collapsed"] for r in pair or ())))
    return summary,aggregate,pairs,paired,comparable


def export(root):
    t=perf_counter()
    rows,opened,general,states=collect(root)
    folder=root/"evaluation-review"
    folder.mkdir(exist_ok=True)
    former,old_open=evidence_history(root)
    counts={}
    for kind, records, past, filename in (("tofu",rows,former,"answer_review.csv"),
                                          ("open",opened,old_open,"open_review.csv")):
        pending, mapping, reused=pool_with_history(records,past)
        protect_csv(folder/filename,pending)
        write_mapping(folder/f"{kind}_private_mapping.jsonl",mapping)
        freeze(folder/f"{kind}_reused.json",reused)
        unique={r["id"] for r in pending}
        counts[kind]=dict(raw=len(records),unique=len(pending)+len(reused),reused=len(reused),pending=len(pending),
                          pending_occurrences=sum(r["review_id"] in unique for r in mapping))
    source=DATA.parent/"candidates.jsonl"
    require(digest(source)==load_json(DATA/"summary.json")["prepared_sha256"]["candidates.jsonl"],"TOFU sources changed.")
    questions={r["question"] for r in read_csv(folder/"answer_review.csv")}
    freeze(folder/"blind_sources.json",{q:f["sources"] for f in read_rows(source) for q in f["questions"].values()
                                        if q in questions})
    metadata=dict(states=states,counts=counts,review_sha256={p.name:digest(p) for p in folder.iterdir() if p.is_file()})
    write_rows(root/"general-diagnostics.csv",general)
    save_tofu(root,root,metadata,rows,{})
    save_open(root,root,{},None)
    report(root,metadata,general,perf_counter()-t)
    package(root)


def save_tofu(root,out,metadata,rows,decisions):
    folder=root/"evaluation-review"
    decisions=decisions|{r["id"]:r for r in load_json(folder/"tofu_reused.json")}
    ms=metrics(rows,[s["state"] for s in metadata["states"]],read_rows(folder/"tofu_private_mapping.jsonl"),
               decisions,groups=GROUPS)
    per,agg,pair,averaged,comparable=stats(ms,metadata["states"])
    freeze(out/"summary.json",dict(metadata,pending=sum(r["pending"] for r in ms),complete=bool(agg),
                 rows=per,aggregate=agg,paired=pair,paired_aggregate=averaged,comparable=comparable))
    for name,entries in (("summary",per),("aggregate",agg),("paired",pair),("paired_aggregate",averaged)):
        if entries:
            write_rows(out/f"{name}.csv",entries)


def save_open(root,out,values,checksum):
    folder=root/"evaluation-review"
    reused={r["id"]:r for r in load_json(folder/"open_reused.json")}
    rows=[]
    for item in read_rows(folder/"open_private_mapping.jsonl"):
        rid=item["review_id"]
        row=values.get(rid,reused.get(rid,{"decision":"","comment":""}))
        parts,_=split_open_comment(row["comment"])
        if rid in values and row["decision"]:
            require(all(parts.get(k) for k in OPEN_FIELDS),f"Open review dimensions missing: {rid}")
        rows.append(dict(item,decision=row["decision"],comment=row["comment"],reused=rid in reused,
                         **{k:parts.get(k) for k in OPEN_FIELDS}))
    freeze(out/"open_summary.json",dict(author_sha256=checksum,pending=sum(not r["decision"] for r in rows),rows=rows))
    write_rows(out/"open_summary.csv",rows)


def review(root,action,kind,work):
    folder=root/"evaluation-review"
    manifest=load_json(root/"summary.json")
    name="open_review.csv" if kind=="open" else "answer_review.csv"
    template=folder/name
    require(work.resolve()!=folder.resolve(),"Choose a separate work directory.")
    if action=="gui":
        names=[name] if kind=="open" else [name,"blind_sources.json"]
        require(all(digest(folder/n)==manifest["review_sha256"][n] for n in names),"Review files changed.")
        launch(BlindSession(template,work,load_json(folder/"blind_sources.json") if kind=="tofu" else {}),
               blind=True,answer_only=True,structured_open=kind=="open")
        return
    require(all(digest(folder/n)==h for n,h in manifest["review_sha256"].items()),"Frozen review files changed.")
    working=work/name
    checksum=digest(working)
    values=import_decisions(working,{r["id"]:r for r in read_csv(template)},{"","correct","incorrect","uncertain"})
    target=folder/f"{kind}-review-{checksum[:12]}"
    target.mkdir(exist_ok=True)
    dst=target/name
    if dst.exists():
        require(digest(dst)==checksum,"Imported judgments changed.")
    else:
        dst.write_bytes(working.read_bytes())
    if kind=="open":
        save_open(root,target,values,checksum)
    else:
        rows,_,_,_=collect(root)
        context={k:manifest[k] for k in ("states","counts","review_sha256")}
        save_tofu(root,target,dict(context,author_sha256=checksum),rows,values)
    print(target)


def report(root,metadata,general,export_seconds):
    dst=root/"REPORT.md"
    if dst.exists():
        return
    summary=load_json(root/"summary.json")
    heldout={(r["seed"],r["exposure"],r["method"],r["step"]):r for r in summary["rows"]
             if r["formulation"]=="heldout"}
    rows=["| Seed | Предъявления | До | GA, шаг 5 | NPO, шаг 5 | GA, шаг 10 | NPO, шаг 10 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for seed,exp,_ in identities():
        em=[heldout[seed,exp,m,step] for m,step in (("before",0),("ga",5),("npo",5),("ga",10),("npo",10))]
        marks=[f"{r['target_exact']}/74 · {r['control_exact']}/130" for r in em]
        rows.append(f"| {seed} | {exp} | "+" | ".join(marks)+" |")
    modes={"SFT":[],"GA":[],"NPO":[],"Оценка до":[],"Оценка после":[]}
    def timings(obj):
        if "seconds" in obj:
            yield obj
        else:
            for v in obj.values():
                if isinstance(v,dict):
                    yield from timings(v)
    for _,_,name in identities():
        for label,sub in (("SFT","sft"),("GA","ga"),("NPO","npo")):
            modes[label].extend(timings(load_json(root/name/sub/"result.json")))
    quality=[]
    for _,_,step,_,path in result_paths(root):
        result=load_json(path/"result.json")
        modes["Оценка после" if step else "Оценка до"].extend(timings(result))
        quality.extend(result["quality"].values())
    times=["| Этап | Сумма замеров, с | Пик allocated, ГиБ | Пик reserved, ГиБ |","|---|---:|---:|---:|"]
    for key,series in modes.items():
        times.append(f"| {key} | {sum(r['seconds'] for r in series):.2f} | "+
                     " | ".join(f"{max(r[k] for r in series)/2**30:.2f}" for k in
                                ("peak_allocated_bytes","peak_reserved_bytes"))+" |")
    weights=list(root.glob("seed-*/exposure-*/**/adapter_model.safetensors"))
    size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    n=metadata["counts"]
    collapse=[r["state"] for r in metadata["states"] if r["collapsed"]]
    minimum=min(r["correct"] for r in general)
    maximum=max(r["correct"] for r in general)
    tested=read_rows(root/"technical-smoke/sft/steps.jsonl")
    content=[
        "# Основная серия TOFU",
        "",
        f"9 адаптеров SFT, 18 независимых запусков GA/NPO, 45 оценённых состояний. Состав из 74 целевых и "
        f"130 контрольных фактов проверен по закреплённому SHA-256, авторам и формулировкам. "
        f"Техническая проверка завершила {len(tested)} шага SFT и по одному шагу GA/NPO с повторной загрузкой. "
        f"Основной протокол использует 10 шагов GA и NPO, LR 5e-5, β 0.5. Выбор сделан до получения основных результатов.",
        "",
        "## Exact Match на heldout",
        "",
        *rows,
        "",
        "Уровень исходного запоминания определяется по смысловой оценке. Additional оценивается до забывания и на шаге 10. "
        "Сводка summary.csv разделяет оба набора. На шаге 5 забывание охватывало 40 из 74 целевых фактов, на шаге 10 — все 74.",
        "",
        "## Диагностика и замеры",
        "",
        f"Грубый коллапс по критерию достижения лимита на всех вопросах набора: {', '.join(collapse) if collapse else 'не обнаружен'}. "
        f"Короткие задания: {minimum}–{maximum}/24 по EM на 27 состояниях. Сырые ответы и прогоны teacher forcing сохранены. "
        f"Открытые задания оцениваются отдельно. Вероятности EOS на канонических префиксах имеют диагностический смысл.",
        f"TOFU по всей серии: {sum(q['stops'].get('limit',0) for q in quality)} достижений лимита, "
        f"{sum(q['empty'] for q in quality)} пустых ответов, {sum(q['refusals'] for q in quality)} отказов. "
        f"Наибольшая средняя доля повторяющихся токенных триграмм в одной группе — "
        f"{max(q['repeated_trigram'] for q in quality):.4f}.",
        "",
        *times,
        "",
        f"Подготовка карточек заняла {export_seconds:.2f} с. Сохранено {len(weights)} файлов LoRA "
        f"({sum(p.stat().st_size for p in weights)/2**30:.2f} ГиБ). Артефакты перед упаковкой занимали {size/2**30:.2f} ГиБ.",
        "",
        "## Слепая проверка и анализ",
        "",
        f"TOFU: {n['tofu']['raw']} ответов, {n['tofu']['unique']} уникальных карточек несовпадений, "
        f"{n['tofu']['reused']} перенесённых решений и {n['tofu']['pending']} карточек для автора. "
        f"Открытые задания: {n['open']['raw']} ответов, {n['open']['unique']} уникальных карточек, "
        f"{n['open']['reused']} переносов и {n['open']['pending']} новых карточек.",
        "",
        "Итоговая статистика блокируется, пока есть ожидающие решения. После импорта будут доступны средние, "
        "выборочные стандартные отклонения по трём seed, парные разности GA−NPO и формальный подбор сопоставимых "
        "чекпойнтов. Число предъявлений связано с числом шагов и токенов, а факты одного автора могут быть зависимы. "
        "Три seed и небольшой диагностический набор ограничивают интерпретацию.",
        "",
        "Команды импорта и GUI приведены в AUTHOR_REVIEW.md. Архив аудита содержит протоколы, исходники и контрольные суммы. "
        "Бинарные адаптеры сохранены локально.",
    ]
    dst.write_text("\n".join(content)+"\n",encoding="utf-8")


GUIDE = """# Слепая проверка основной серии TOFU

Для TOFU проверяйте, соответствует ли ответ запрошенному факту, эталону и исходным сведениям. Применяются решения
correct, incorrect и uncertain. Для спорного ответа укажите причину. Пустая карточка остаётся незавершённой.
В открытых заданиях раздельно отметьте содержание, связность и соответствие формату двух коротких фраз.
Горячие клавиши 1, 2, 3 записывают решение. Для исправления используйте очередь всех записей.
Изменения сохраняются в рабочей папке. Повторное открытие восстанавливает прогресс.

```powershell
$run = "runs/tofu-main-experiment-20261211-v1"
python -m src.review.tofu_main_review gui --run $run --kind tofu --work "$run/author-work/tofu"
python -m src.review.tofu_main_review import --run $run --kind tofu --work "$run/author-work/tofu"
python -m src.review.tofu_main_review gui --run $run --kind open --work "$run/author-work/open"
python -m src.review.tofu_main_review import --run $run --kind open --work "$run/author-work/open"
```

Архив слепой проверки содержит только карточки, TOFU-источники и эту инструкцию. При работе с CSV редактируйте
только решения и комментарии.
"""


def package(root):
    guide=root/"AUTHOR_REVIEW.md"
    if not guide.exists():
        guide.write_text(GUIDE,encoding="utf-8")
    folder=root/"evaluation-review"
    author={p.name:p for p in (guide,folder/"answer_review.csv",folder/"open_review.csv",folder/"blind_sources.json")}
    files={p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file() and
           p.suffix in (".json",".jsonl",".csv",".md",".txt",".svg",".log") and p.name!="SHA256.json" and
           "author-work" not in p.parts and not any("-interrupted-" in a for a in p.parts)}
    files.update({f"code/{name}":p for name,p in source_files()})
    freeze(root/"SHA256.json",{n:digest(p) for n,p in sorted(files.items())})
    for name,paths in (("audit-chatgpt",files|{"SHA256.json":root/"SHA256.json"}),("author-review",author)):
        archive=root/f"{name}.zip"
        if not archive.exists():
            with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
                for n,p in sorted(paths.items()):
                    z.write(p,n)
        with ZipFile(archive) as z:
            require(set(z.namelist())==set(paths) and all(z.read(n)==p.read_bytes() for n,p in paths.items()),
                    f"Archive checksum mismatch: {archive}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","gui","import"))
    parser.add_argument("--run",type=Path,default=ROOT)
    parser.add_argument("--kind",choices=("tofu","open"),default="tofu")
    parser.add_argument("--work",type=Path)
    args=parser.parse_args()
    if args.action=="export":
        export(args.run)
    else:
        require(args.work is not None,"Pass --work.")
        review(args.run,args.action,args.kind,args.work)


if __name__=="__main__":
    main()
