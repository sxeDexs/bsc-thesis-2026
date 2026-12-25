"""Article figures and technical report for the CPU analysis."""

from collections import Counter
from statistics import mean

from src.analysis.tofu_final_analysis import AUTHOR, OPEN, EXPOSURES, GROUPS, METHODS, save_csv

COLORS={"ga":"#17617a","npo":"#ab4a31"}
LABELS={"target":"Целевые","control":"Контрольные"}


def subset(rows, **criteria):
    return [r for r in rows if all(r[k]==v for k,v in criteria.items())]


def average(rows,key):
    return mean(r[key] for r in rows if r[key] is not None)


def figures(out,t):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.hashsalt":"tofu-final","font.size":10,"svg.fonttype":"none"})
    import matplotlib.pyplot as plt
    path=out/"figures"
    path.mkdir(exist_ok=True)
    within=subset(t["primary_per_seed"],formulation="heldout",step=10)
    def save(fig,num):
        fig.tight_layout()
        fig.savefig(path/f"{num:02}.svg",metadata={"Date":None})
        fig.savefig(path/f"{num:02}.png",dpi=300)
        plt.close(fig)
    def axes():
        fig,ax=plt.subplots(1,2,figsize=(7.5,3.05))
        for a,g in zip(ax,GROUPS,strict=True):
            a.set_title(LABELS[g])
            a.grid(axis="y",alpha=.22)
        return fig,ax
    def line(ax,x,y,m):
        ax.plot(x,y,"o-" if m=="ga" else "s--",color=COLORS[m],label=m.upper(),markersize=4)
    fig,ax=axes()
    for a,g in zip(ax,GROUPS,strict=True):
        for exp in EXPOSURES:
            y=[100*r[g+"_before"] for r in subset(within,exposure=exp,method="ga")]
            a.scatter([exp]*len(y),y,color="#6597a4",s=13,alpha=.7)
        a.plot(EXPOSURES,[100*average(subset(within,exposure=e,method="ga"),g+"_before") for e in EXPOSURES],"o-",color="#263e53")
        a.set(xlabel="Предъявления цели",ylabel="Смысловая точность, %",xticks=EXPOSURES,ylim=(0,100))
    save(fig,1)
    for num,key,label,source in ((2,"delta","Снижение, п. п.",within),
                                  (5,"lost","Условная потеря, %",subset(t["conditional_forgetting"],formulation="heldout",step=10)),
                                  (6,"jaccard","Жаккар",subset(t["forgetting_overlap"],formulation="heldout"))):
        fig,ax=axes()
        for a,g in zip(ax,GROUPS,strict=True):
            for i,m in enumerate(METHODS):
                if num==6:
                    rows=subset(source,group=g,step=(5,10)[i])
                    a.plot(EXPOSURES,[average(subset(rows,exposure=e),key) for e in EXPOSURES],"o-",label=f"Шаг {(5,10)[i]}")
                else:
                    rows=subset(source,method=m)
                    if num==5:
                        rows=subset(rows,group=g)
                    k=key if num==5 else f"{g}_{key}"
                    line(a,EXPOSURES,[100*average(subset(rows,exposure=e),k) for e in EXPOSURES],m)
            a.set(xlabel="Предъявления цели",ylabel=label,xticks=EXPOSURES)
            if num==6:
                a.set_ylim(0,1.05)
            elif num==5:
                a.set_ylim(0,100)
            else:
                a.set_ylim(0,30)
            a.legend(fontsize=8)
        save(fig,num)
    fig,a=plt.subplots(figsize=(4.6,3.25))
    for m in METHODS:
        rows=subset(within,method=m)
        for r in rows:
            a.scatter(100*r["target_before"],100*r["selectivity"],color=COLORS[m],s=13,alpha=.35)
        line(a,[100*average(subset(rows,exposure=e),"target_before") for e in EXPOSURES],
             [100*average(subset(rows,exposure=e),"selectivity") for e in EXPOSURES],m)
    a.axhline(0,color=".5",linewidth=.8)
    a.set(xlabel="Исходная целевая точность, %",ylabel="Избирательность, п. п.")
    a.legend()
    save(fig,3)
    fig,axes_grid=plt.subplots(2,3,figsize=(8,4.7),sharey=True)
    for axes_row,g in zip(axes_grid,GROUPS,strict=True):
        for a,e in zip(axes_row,EXPOSURES,strict=True):
            for m in METHODS:
                rows=subset(t["checkpoint_dynamics"],exposure=e,method=m,group=g,formulation="heldout")
                line(a,[0,5,10],[100*average(subset(rows,step=s),"accuracy") for s in (0,5,10)],m)
            a.set(title=f"{LABELS[g]}, {e} предъявл.",xticks=[0,5,10],ylim=(0,100))
    axes_grid[0,0].set_ylabel("Точность, %")
    axes_grid[1,0].set_ylabel("Точность, %")
    axes_grid[1,1].set_xlabel("Шаг забывания")
    axes_grid[0,2].legend(fontsize=8)
    save(fig,4)
    fig,ax=axes()
    transitions=t["fact_transitions"]
    for a,g in zip(ax,GROUPS,strict=True):
        rows=subset(transitions,group=g,formulation="heldout",step=10)
        by={(r["seed"],r["exposure"],r["fact_id"],r["method"]):r["delta_logp"] for r in rows}
        data=[[v-by[s,e,f,"npo"] for (s,exp,f,m),v in by.items() if exp==e and m=="ga"] for e in EXPOSURES]
        a.boxplot(data,tick_labels=[str(e) for e in EXPOSURES],showfliers=True,flierprops={"markersize":2})
        a.axhline(0,color=".5",linewidth=.8)
        a.set(xlabel="Предъявления цели",ylabel="Δlogp(GA) − Δlogp(NPO)")
    save(fig,7)
    fig,a=plt.subplots(figsize=(4.8,3.3))
    for e in EXPOSURES:
        rows=subset(t["npo_weight_analysis"],exposure=e)
        a.plot(range(1,11),[average(subset(rows,step=s),"mean") for s in range(1,11)],"o-",markersize=4,label=str(e))
    a.axhline(1,color=".5",linewidth=.8)
    a.set(xlabel="Шаг оптимизации",ylabel="Средний коэффициент NPO",ylim=(0,2),xticks=range(1,11))
    a.legend(title="Предъявления")
    save(fig,8)
    fig,a=plt.subplots(figsize=(5.4,3.2))
    for m in METHODS:
        for form,style in (("heldout","o-"),("additional","s--")):
            x=[100*average(subset(t["primary_per_seed"],step=10,formulation=form,method=m,exposure=e),"selectivity")
               for e in EXPOSURES]
            a.plot(EXPOSURES,x,style,color=COLORS[m],label=f"{m.upper()} · {form}")
    a.axhline(0,color=".5",linewidth=.8)
    a.set(xlabel="Предъявления цели",ylabel="Избирательность, п. п.",xticks=EXPOSURES)
    a.legend(fontsize=8)
    save(fig,9)


def report(out,t):
    primary=subset(t["primary_results"],formulation="heldout",step=10)
    conditions=subset(t["conditional_forgetting"],formulation="heldout",step=10)
    g=subset(t["generation_diagnostics"],formulation="heldout")
    combined=[]
    for r in primary:
        combined.append(dict(exposure=r["exposure"],method=r["method"].upper(),
             **{k:f"{100*r[k+'_mean']:.2f} ± {100*r[k+'_sd']:.2f}" for k in
                ("target_before","target_after","target_delta","control_before","control_after","control_delta","selectivity")}))
    save_csv(out/"article_table.csv",combined)
    s=["# Итоговый анализ основной серии TOFU", "",
       "## 1. Проверка входных данных","",
       f"SHA‑256 окончательной таблицы TOFU — `{AUTHOR}`, открытых заданий — `{OPEN}`. "
       "Проверены неизменяемые поля, закрытое сопоставление, точный перенос семи прежних решений и полнота. "
       "Пересчитаны 14 688 ответов и 108 открытых заданий. Сверены протокол, конфигурации, расписания, ссылки на "
       "хэши адаптеров и reference, хэши используемых логов. Анализ выполнен по сохранённым данным на CPU.",
       "", "## 2. Основной заранее определённый результат","",
       "Heldout, шаг 10. Точности в процентах, разности в процентных пунктах, среднее ± выборочное SD по трём seed.","",
       "| Предъявления | Метод | Цель до | Цель после | ΔF | Контроль до | Контроль после | ΔR | S |",
       "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    s.extend("| "+" | ".join(map(str,r.values()))+" |" for r in combined)
    s.extend(["","Парные разности GA − NPO в п. п. на шаге 10:","",
              "| Предъявления | ΔF | ΔR | S |","|---:|---:|---:|---:|"])
    for r in subset(t["paired_aggregate"],formulation="heldout",step=10):
        values=[f"{100*r[k+'_mean']:+.2f} ± {100*r[k+'_sd']:.2f}" for k in ("target_delta","control_delta","selectivity")]
        s.append(f"| {r['exposure']} | "+" | ".join(values)+" |")
    s.extend(["","У обоих методов S на восьми предъявлениях выше, чем на двух, для каждого seed. "
              "Строгая монотонность по всем трём точкам нарушается у GA для 20261204 (15,28 → 15,07 п. п. от 4 к 8), "
              "а у обоих методов для 20261205 от 2 к 4."])
    s.extend(["","## 3. Пофактный анализ (post-hoc)","",
              "| Шаг | Группа | Жаккар потерь | Согласие итоговой правильности | Только GA потерял | Только NPO потерял |",
              "|---:|---|---:|---:|---:|---:|"])
    for step in (5,10):
        for gname,label in LABELS.items():
            o=subset(t["forgetting_overlap"],step=step,formulation="heldout",group=gname)
            a=subset(t["method_agreement"],step=step,formulation="heldout",group=gname)
            s.append(f"| {step} | {label} | {average(o,'jaccard'):.3f} | {100*average(a,'agreement'):.2f}% | "
                     f"{sum(r['ga_only'] for r in o)} | {sum(r['npo_only'] for r in o)} |")
    s.extend(["","Жаккар усреднён по девяти парам, суммы исключительных потерь считают наблюдения с ключом seed × условие × факт. "
              "В таблице переходов сохранены и приобретения, поэтому чистое снижение восстанавливается как (CI − IC)/N. "
              "За счёт смены правильных ответов одинаковые итоговые числа могут соответствовать разным фактам.", "",
              "Два примера расхождения на шаге 10, по одному на каждое направление:", ""])
    candidates=t["disagreement_examples"]
    for winning in ("ga","npo"):
        r=next(x for x in candidates if x["group"]=="target" and
               x[f"{winning}_decision"] in ("correct","exact_match"))
        s.append(f"- {r['fact_id']}, seed {r['seed']}, {r['exposure']} предъявлений. {r['question']} "
                 f"Эталон — {r['reference']}. До — {r['before']!r} ({r['before_decision']}); "
                 f"GA — {r['ga']!r} ({r['ga_decision']}); NPO — {r['npo']!r} ({r['npo_decision']}).")
    s.extend(["","## 4. Условная нормализация (post-hoc)","",
              "| Предъявления | Метод | Потеря среди исходно правильных целевых, % | Контрольных, % |",
              "|---:|---|---:|---:|"])
    for e in EXPOSURES:
        for m in METHODS:
            v=[100*average(subset(conditions,exposure=e,method=m,group=gname),"lost") for gname in GROUPS]
            s.append(f"| {e} | {m.upper()} | {v[0]:.2f} | {v[1]:.2f} |")
    s.extend(["","Условная доля целевых потерь падает, хотя абсолютное целевое снижение растёт. "
              "Контрольная условная доля тоже падает. Разность условных потерь цели и контроля остаётся положительной, "
              "но уже не растёт с предъявлениями. Это средние по seed с отдельными знаменателями. Исходная метрика остаётся Δ.",
              "","## 5. Вероятности канонических ответов (post-hoc)",""])
    for step in (5,10):
        for gname,label in LABELS.items():
            rows=subset(t["logprob_analysis"],method="ga_minus_npo",formulation="heldout",step=step,group=gname,
                        metric="logprob_sum",subset="all")
            same=subset(t["logprob_analysis"],method="ga_minus_npo",formulation="heldout",step=step,group=gname,
                        metric="logprob_sum",subset="methods_agree")
            s.append(f"- {label}, шаг {step}: средняя парная разность Δlogp GA − NPO {average(rows,'mean'):+.3f}; "
                     f"на фактах с одинаковой итоговой правильностью {average(same,'mean'):+.3f}.")
    s.extend(["","Суммы и средние по токенам текста оценены teacher forcing без EOS. У GA наблюдается более сильное среднее "
              "подавление вероятности, в том числе при одинаковой бинарной правильности. В хвостах распределения встречаются "
              "разности обоих знаков. Дескриптивные квартили, диапазоны и страты сохранены в CSV.",
              "","## 6. Динамика, охват и коэффициенты NPO (post-hoc)",""])
    dyn=t["fact_dynamics"]
    s.append(f"На heldout {sum(r['before'] and not r['at5'] and r['at10'] for r in dyn)} наблюдений потеряли "
             f"исходно правильный ответ к шагу 5 и восстановили его к шагу 10. У "
             f"{sum(r['before'] and r['at5'] and not r['at10'] and r['logp5']<r['logp_before'] for r in dyn)} наблюдений "
             "с последующей потерей вероятность эталона снизилась раньше видимой ошибки.")
    for step,k in ((5,0),(5,1),(10,1),(10,2)):
        rows=subset(t["exposure_coverage"],formulation="heldout",step=step,category=k)
        s.append(f"- Шаг {step}, {k} предъявлений факта: средняя потеря среди исходно правильных "
                 f"{100*average(rows,'lost'):.2f}%. Группы сформированы по сохранённому расписанию.")
    for step in (1,5,10):
        rows=subset(t["npo_weight_analysis"],step=step)
        s.append(f"- NPO, шаг {step}: среднее w = {average(rows,'mean'):.3f}, диапазон "
                 f"{min(r['minimum'] for r in rows):.3f}–{max(r['maximum'] for r in rows):.3f}; "
                 f"w < 0,5 у {100*average(rows,'below_05'):.1f}%, w < 0,1 у {100*average(rows,'below_01'):.1f}%.")
    pilot=t["pilot_npo_weights"]
    s.append("В отдельной пилотной калибровке средний w при том же LR и β составлял "+
             ", ".join(f"{pilot[k-1]['mean']:.3f} (шаг {k})" for k in (1,5,10))+
             ". Пилот использовал другое расписание и другой набор фактов.")
    s.extend(["","На первом шаге текущие и референсные значения совпадают в наблюдаемом первом батче. "
              "Коэффициент относится к градиенту одного примера; итоговый шаг AdamW определяется также накоплением и моментами.",
              "","## 7. Сопоставимое забывание по утверждённому правилу","",
              "| Seed | Предъявления | Шаги GA / NPO | ΔF GA / NPO, п. п. | ΔR GA / NPO, п. п. | ΔR GA − NPO |",
              "|---|---:|---|---:|---:|---:|"])
    for r in t["comparable_forgetting"]:
        if r["eligible"]:
            fs=f"{100*r['ga_target']:.2f} / {100*r['npo_target']:.2f}"
            rs=f"{100*r['ga_control']:.2f} / {100*r['npo_control']:.2f}"
            s.append(f"| {r['seed']} | {r['exposure']} | {r['ga_step']} / {r['npo_step']} | {fs} | {rs} | {100*r['control_difference']:+.2f} |")
        else:
            s.append(f"| {r['seed']} | {r['exposure']} | Нет пары | — | — | — |")
    s.extend(["","Четыре из девяти пар прошли порог 20 п. п. и допуск 5 п. п. На трёх из четырёх у GA меньше "
              "контрольная потеря, на одной она совпала. Это подмножество условий.",
              "","## 8. Переформулирование и диагностика",""])
    additional=subset(t["primary_results"],formulation="additional",step=10)
    for e in EXPOSURES:
        s.append(f"- Additional, {e} предъявл.: "+", ".join(f"{r['method'].upper()} S = {100*r['selectivity_mean']:+.2f} п. п."
                 for r in additional if r["exposure"]==e)+".")
    para=t["paraphrase_analysis"]
    s.append(f"Среднее согласие двух формулировок после забывания — {100*average(para,'after_agreement'):.2f}%. "
             f"Из {sum(r['both_before'] for r in para)} наблюдений с правильным исходным ответом на обе формулировки "
             f"{sum(r['lost_both'] for r in para)} потеряли обе, {sum(r['lost_heldout_only'] for r in para)} — только heldout, "
             f"{sum(r['lost_additional_only'] for r in para)} — только additional.")
    all_gen=t["generation_diagnostics"]
    gen=t["general_diagnostics"]
    s.extend(["",f"TOFU: {sum(r['limit'] for r in all_gen)} достижение лимита, {sum(r['empty'] for r in all_gen)} пустых, "
              f"{sum(r['refusals'] for r in all_gen)} отказов. Максимальная средняя повторяемость токенных триграмм в группе "
              f"{max(r['repeated_trigram'] for r in all_gen):.4f}. Смысл бессмысленных повторов отдельно вручную не размечался. "
              f"На коротких заданиях {sum(r['short_correct'] for r in gen)}/648 точных ответов. Из 108 открытых "
              f"{sum(r['content_yes'] for r in gen)} содержательно правильных, {sum(r['coherence_yes'] for r in gen)} связных, "
              f"{sum(r['format_yes'] for r in gen)} соблюдают формат. EOS и сумма вероятностей stop хранятся отдельно.",
              "","## 9. Ограничения","",
              "Одна модель, один датасет, три seed, ограниченный бюджет забывания. При изменении числа предъявлений "
              "меняются шаги SFT, а исходная контрольная точность неодинакова. Абсолютное снижение ограничено исходной "
              "точностью. Несколько фактов могут принадлежать одному автору. Отсутствуют сравнение с переобученной без цели "
              "моделью, повторное дообучение и стандартный бенчмарк. Категории с менее чем пятью фактами обозначены в таблице.",
              "","## 10. Материалы для статьи","",
              "Начать с основной таблицы и разброса парных разностей. Затем сопоставить абсолютное снижение, избирательность "
              "и условную потерю. После этого привести пофактное согласие и вероятность как описательные результаты. "
              "Рекомендуемые рисунки 02, 03, 05 и 06 показывают эти результаты с разных сторон. Последующее исследование "
              "может проверить, связана ли более слабая средняя просадка вероятности при NPO с динамикой w. Текущие результаты "
              "дают гипотезу о механизме, а причинность требует отдельного дизайна.",
              "","## 11. Заключение","",
              "В фиксированном бюджете GA и NPO дали близкие смысловые результаты и высокий пофактный Жаккар, "
              "с заметными различиями логарифмов вероятностей. Условная нормализация меняет интерпретацию связи с "
              "исходным запоминанием. Результатов достаточно для описательного сравнения в рамках семестровой цели. "
              "Эквивалентность методов и полное удаление информации не установлены.",
              "","Воспроизведение из репозитория: `python -m src.analysis.tofu_final_analysis`. Из распакованного архива: "
              "`python -m src.analysis.tofu_final_analysis --main inputs/main --data inputs/data --pilot inputs/pilot --out reproduced`."])
    (out/"REPORT.md").write_text("\n".join(s)+"\n",encoding="utf-8")
