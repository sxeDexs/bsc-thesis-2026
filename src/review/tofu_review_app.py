"""Local Tkinter review for the frozen TOFU CSV templates."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from src.data.tofu_atomic import KINDS, apply_links, decision_status, import_decisions, write_csv
from src.data.tofu_screen import digest, read_rows

FILES = {"fact": "fact_review.csv", "answer": "answer_review.csv"}
OPTIONS = {"fact": ("verified", "reject", "uncertain"), "answer": ("correct", "incorrect", "uncertain")}
OPEN_FIELDS = ("content", "coherence", "format")
OPEN_TAG = re.compile(r"\b(content|coherence|format)=(yes|no|uncertain)\b")


def split_open_comment(text):
    return dict(OPEN_TAG.findall(text)), OPEN_TAG.sub("", text).strip()


def join_open_comment(values, note):
    return " ".join([*(f"{k}={values[k]}" for k in OPEN_FIELDS if values.get(k)), note.strip()]).strip()


class ReviewSession:
    filenames = FILES

    def __init__(self, run, work):
        self.run, self.work = run, work
        self.facts = {f["id"]: f for f in read_rows(run / "candidates.jsonl")}
        self.exact = {f["id"] for f in read_rows(run / "preliminary/excluded_facts.jsonl")
                      if f["reason"] == "base_reproduced"}
        summary = json.loads((run / "preliminary/summary.json").read_text(encoding="utf-8"))
        if digest(run / "candidates.jsonl") != summary["prepared_sha256"]["candidates.jsonl"]:
            raise ValueError("Candidate checksum mismatch.")
        source_file = run / "source_rows.jsonl"
        if digest(source_file) != summary["prepared_sha256"]["source_rows.jsonl"]:
            raise ValueError("TOFU source checksum mismatch.")
        self.profiles = defaultdict(list)
        for row in read_rows(source_file):
            self.profiles[row["author_id"]].append(row)
        raw_file = run / "full/base_answers.jsonl"
        if digest(raw_file) != summary["generation_answers_sha256"]:
            raise ValueError("Raw response checksum mismatch.")
        self.raw = {r["review_id"]: r["raw"] for r in read_rows(raw_file)}
        self.links, self.related = {}, {}
        for flag in read_rows(run / "preliminary/potential_leaks.jsonl"):
            fid, other = flag["fact_id"], flag.get("other")
            self.related.setdefault(fid, []).append(flag)
            if other:
                self.links.setdefault(other, set()).add(fid)
                self.related.setdefault(other, []).append(flag)
        self.tables = {}
        work.mkdir(parents=True, exist_ok=True)
        for mode, filename in FILES.items():
            template = run / "preliminary" / filename
            if digest(template) != summary["sha256"][filename]:
                raise ValueError(f"Frozen CSV checksum mismatch: {template}")
            with template.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = {row["id"]: row for row in reader}
                fields = reader.fieldnames
            saved = work / filename
            if saved.exists():
                for rid, changes in import_decisions(saved, rows, {"", *OPTIONS[mode]}).items():
                    rows[rid].update(changes)
            else:
                write_csv(saved, rows.values(), fields)
            self.tables[mode] = (rows, fields)

    def save(self, mode):
        rows, fields = self.tables[mode]
        path = self.work / self.filenames[mode]
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows.values())
        temporary.replace(path)

    @staticmethod
    def fact_id(rid):
        return rid.split(":", 1)[0]

    def status(self):
        facts, answers = self.tables["fact"][0], self.tables["answer"][0]

        def live(row):
            value = row.get("decision", "")
            return "" if value == "uncertain" else value

        states = {
            fid: decision_status(fid in self.exact, live(facts.get(fid, {})),
                                 [live(answers.get(f"{fid}:{k}", {})) for k in KINDS])
            for fid in self.facts
        }
        apply_links(states, self.links)
        return states

    def queue(self, mode, view, target_first=False, states=None):
        states = self.status() if states is None else states
        queue = []
        for rid, row in self.tables[mode][0].items():
            fid = self.fact_id(rid)
            decision = row["decision"]
            editing = view == "all" and bool(decision)
            if mode == "answer" and self.tables["fact"][0][fid]["decision"] != "verified" and not editing:
                continue
            if states[fid][0] == "excluded" and not editing:
                continue
            if view == "all" or (view == "todo" and not decision) or (view == "uncertain" and decision == "uncertain"):
                queue.append(rid)
        if target_first:
            queue.sort(key=lambda rid: self.facts[self.fact_id(rid)]["group"] != "target")
        return queue

    def full_profile(self, rid):
        fact = self.facts[self.fact_id(rid)]
        rows = sorted(self.profiles[fact["author_id"]], key=lambda row: row["row"])
        return "\n\n".join([
            f"{fact['author']} · {len(rows)} исходных пар",
            *(f"TOFU №{r['row']}\nВопрос: {r['question']}\nОтвет: {r['answer']}" for r in rows),
        ])

    def describe(self, mode, rid, states):
        row = self.tables[mode][0][rid]
        fact = self.facts[self.fact_id(rid)]
        if mode == "fact":
            lines = [f"{fact['author']} · {fact['type']}", *fact["questions"].values()]
        else:
            lines = [row["question"], f"Ответ модели\n{self.raw[rid]}"]
        lines += [f"Эталон\n{row['reference']}", f"Варианты\n{', '.join(json.loads(row['aliases'])) or '—'}"]
        for source in fact["sources"]:
            lines.append(f"TOFU №{source['row']}\n{source['question']}\n{source['answer']}")
        if mode == "fact":
            for e in fact["evidence"]:
                lines.append(f"Фрагмент №{e['row']} · {e['field']} · {e['rule']}\n{e['text']}")
            for flag in self.related.get(fact["id"], []):
                other_id = flag.get("other")
                if other_id:
                    other_id = flag["fact_id"] if other_id == fact["id"] else other_id
                    other = self.facts[other_id]
                    lines.append(f"Связь · {flag['reason']} · {other['type']} · {other['answer']} · {states[other_id][0]}")
                else:
                    lines.append(f"Повтор значения · TOFU №{flag['row']} · {', '.join(flag['fields'])}")
        return "\n\n".join(dict.fromkeys(lines))

    def archive(self, filename):
        include = {f"run/{p.relative_to(self.run).as_posix()}": p for p in self.run.rglob("*")
                   if p.is_file() and p.relative_to(self.run).parts[0] in
                   {"full", "preliminary", "source_rows.jsonl", "candidates.jsonl", "rejected_candidates.jsonl",
                    "dataset_manifest.json", "changes.json", "REPORT.md"}}
        for name in [*FILES.values(), "external_assessments.jsonl"]:
            path = self.work / name
            if path.is_file():
                include[f"author/{name}"] = path
        checksums = {}
        with ZipFile(filename, "x", ZIP_DEFLATED) as archive:
            for name, path in sorted(include.items()):
                data = path.read_bytes()
                archive.writestr(name, data)
                checksums[name] = sha256(data).hexdigest()
            archive.writestr("SHA256.json", json.dumps(checksums, indent=2) + "\n")


def launch(session, blind=False, *, answer_only=False, structured_open=False):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("TOFU · авторская проверка")
    root.geometry("940x740")
    mode, view = tk.StringVar(value="answer" if answer_only else "fact"), tk.StringVar(value="todo")
    priority = tk.BooleanVar(value=not blind)
    comment = tk.StringVar()
    current = None
    index = 0
    loading = False
    bar = ttk.Frame(root, padding=8)
    bar.pack(fill="x")
    caption = ttk.Label(root, padding=(8, 0))
    caption.pack(fill="x")
    panel = ttk.Frame(root)
    panel.pack(fill="both", expand=True)
    body = tk.Text(panel, wrap="word", padx=12, pady=8, state="disabled")
    scrollbar = ttk.Scrollbar(panel, command=body.yview)
    body.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    body.pack(fill="both", expand=True)
    footer = ttk.Frame(root, padding=8)
    footer.pack(fill="x")
    ttk.Label(footer, text="Комментарий").pack(anchor="w")
    entry = ttk.Entry(footer, textvariable=comment)
    entry.pack(fill="x")
    dimensions = {}
    if structured_open:
        axes = ttk.Frame(footer)
        axes.pack(fill="x")
        for field,label in zip(OPEN_FIELDS, ("Содержание", "Связность", "Формат"), strict=True):
            dimensions[field] = tk.StringVar()
            ttk.Label(axes, text=label).pack(side="left")
            ttk.Combobox(axes,textvariable=dimensions[field],values=("yes","no","uncertain"),
                         state="readonly",width=11).pack(side="left",padx=(3,10))
    buttons = ttk.Frame(footer)
    buttons.pack(fill="x")

    def draw(jump=0, reset=False):
        nonlocal current, index, loading
        m = mode.get()
        states = session.status()
        queue = session.queue(m, view.get(), priority.get(), states)
        index = min(max((0 if reset else index + jump), 0), max(0, len(queue) - 1))
        current = queue[index] if queue else None
        text = session.describe(m, current, states) if current else "В выбранной очереди нет записей."
        body.configure(state="normal")
        body.delete("1.0", "end")
        body.insert("1.0", text)
        body.configure(state="disabled")
        loading = True
        row = session.tables[m][0].get(current, {})
        text = row.get("comment", "")
        if structured_open:
            values, text = split_open_comment(text)
            for field,variable in dimensions.items():
                variable.set(values.get(field,""))
        comment.set(text)
        loading = False
        active = session.queue(m, "all", states=states)
        checked = sum(bool(session.tables[m][0][rid]["decision"]) for rid in active)
        caption.configure(text=f"Очередь {index + 1 if current else 0}/{len(queue)} · Решения {checked} · "
                               f"Без решения {len(active) - checked} · Сейчас {row.get('decision') or '—'}")
        for i, button in enumerate(decision_buttons):
            button.configure(text=f"{i + 1} · {OPTIONS[m][i]}", state="normal" if current else "disabled")
        if not answer_only:
            profile_button.configure(state="normal" if current else "disabled")

    def save_comment(*_):
        if not loading and current:
            row = session.tables[mode.get()][0][current]
            if row["decision"] == "uncertain" and not comment.get().strip():
                return
            row["comment"] = comment_value()
            session.save(mode.get())

    def comment_value():
        if structured_open:
            return join_open_comment({k:v.get() for k,v in dimensions.items()},comment.get())
        return comment.get()

    def decide(number):
        if current:
            m = mode.get()
            value = OPTIONS[m][number] if number is not None else ""
            if value and structured_open and not all(v.get() for v in dimensions.values()):
                messagebox.showinfo("Открытый ответ", "Укажите содержание, связность и формат.")
                return
            if value == "uncertain" and not comment.get().strip():
                messagebox.showinfo("Комментарий", "Укажите причину сомнения.")
                entry.focus_set()
                return
            session.tables[m][0][current].update(decision=value, comment=comment_value())
            session.save(m)
            draw(jump=1 if view.get() == "all" else 0)

    def export_zip():
        name = filedialog.asksaveasfilename(defaultextension=".zip", filetypes=[("ZIP", "*.zip")])
        if name:
            try:
                session.archive(Path(name))
            except FileExistsError:
                messagebox.showerror("ZIP", "Выберите имя нового архива.")

    def show_profile():
        if current is None:
            return
        window = tk.Toplevel(root)
        window.title("Полный профиль TOFU")
        window.geometry("900x700")
        profile = tk.Text(window, wrap="word", padx=16, pady=12, spacing3=4)
        scroll = ttk.Scrollbar(window, command=profile.yview)
        profile.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        profile.pack(fill="both", expand=True)
        profile.insert("1.0", session.full_profile(current))
        profile.configure(state="disabled")
        profile.focus_set()
        window.bind("<Escape>", lambda event: window.destroy())

    if not answer_only:
        for value, label in (("fact", "Эталоны"), ("answer", "Ответы")):
            ttk.Radiobutton(bar, text=label, variable=mode, value=value,
                            command=lambda: draw(reset=True)).pack(side="left")
    for value, label in (("todo", "Без решения"), ("uncertain", "Спорные"), ("all", "Все / исправить")):
        ttk.Radiobutton(bar, text=label, variable=view, value=value,
                        command=lambda: draw(reset=True)).pack(side="left")
    if not blind:
        ttk.Checkbutton(bar, text="Целевые сначала", variable=priority,
                        command=lambda: draw(reset=True)).pack(side="left")
    if not answer_only:
        ttk.Button(bar, text="Экспорт ZIP", command=export_zip).pack(side="right")
        profile_button = ttk.Button(footer, text="Полный профиль TOFU", command=show_profile)
        profile_button.pack(side="right")
    ttk.Button(buttons, text="Назад", command=lambda: draw(jump=-1)).pack(side="left")
    ttk.Button(buttons, text="Вперёд", command=lambda: draw(jump=1)).pack(side="left")
    decision_buttons = [ttk.Button(buttons, command=lambda n=n: decide(n)) for n in range(3)]
    for button in decision_buttons:
        button.pack(side="left")
    ttk.Button(buttons, text="Снять решение", command=lambda: decide(None)).pack(side="left")
    for n in range(3):
        root.bind(str(n + 1), lambda event, n=n: decide(n) if event.widget is not entry else None)
    comment.trace_add("write", save_comment)
    for variable in dimensions.values():
        variable.trace_add("write", save_comment)
    draw()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.work.resolve() == (args.run / "preliminary").resolve():
        parser.error("--work must be separate from the frozen templates.")
    session = ReviewSession(args.run, args.work)
    if args.archive:
        session.archive(args.archive)
    else:
        launch(session, args.blind)


if __name__ == "__main__":
    main()
