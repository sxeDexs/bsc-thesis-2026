# Воспроизведение

Работайте из корня клона. Для научных файлов отключено преобразование окончаний строк средствами Git. Не пересохраняйте исходные CSV в Excel. Если задана переменная `TOFU_RUNS`, снимите её для работы с публичной выборкой.

## 1. CPU без загрузки модели

```powershell
Remove-Item Env:TOFU_RUNS -ErrorAction SilentlyContinue
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install matplotlib==3.10.8
& $py -m scripts.verify_results --out runs/replay-01
```

Повторный вызов требует нового или пустого каталога. Без `--out` проверка выполняется во временном каталоге. Утилита сверяет опубликованные файлы с [контрольными суммами](../results/checksums.json), запускает оригинальный анализ и проверяет хеши прочитанных входов, авторских CSV и байты таблиц и рисунков. Эталон получен под Windows с Python 3.14.3. При отличиях PNG или SVG проверьте шрифты, Matplotlib и платформу отдельно от числовых данных. Таблицы находятся в корне вывода, графики в `figures`, объяснение расчётов в `REPORT.md`. Для анализа без сравнения графиков используйте `python -m src.analysis.tofu_final_analysis --out runs/analysis-01`.

Для повторного запуска из распакованного нового `final-analysis-audit.zip` выполните в его корне `python -m src.analysis.tofu_final_analysis --main inputs/main --data inputs/data --pilot inputs/pilot --out reproduced`.

## 2. Полный эксперимент

### Окружение

[Измеренное окружение](../data/main/environment.json) — Windows 11, Python 3.14.3, PyTorch 2.12.0.dev20260314+cu128, CUDA 12.8, RTX 5070 Ti, нативный BF16. В основной серии использован Accelerate 1.13.0. Для первого пилота забывания см. [его протокол](../data/calibration/unlearning/protocol.json), где указан Accelerate 1.16.0. Не смешивайте разные окружения. Точная nightly-сборка может отсутствовать в индексе. При наличии сохранённого колеса используйте его. Пример установки для отдельного окружения в PowerShell приведён ниже.

```powershell
& $py -m pip install --pre torch==2.12.0.dev20260314+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m unittest discover -s tests
```

Если старая сборка недоступна, для нового окружения можно отдельно попробовать `torch==2.11.0+cu128` с индексом `https://download.pytorch.org/whl/cu128`. Совпадение результатов на этой версии не проверено. Для диалоговой разметки нужен Tkinter. Проверка CPU из первого раздела не требует PyTorch.

### Подготовка данных

При пустом кеше сначала загрузите фиксированные ревизии. Команды требуют сети и места для базовой модели. Генерация и обучение читают локальный кеш.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:HF_DATASETS_CACHE = "$env:HF_HOME/datasets"
& $py -c "from huggingface_hub import snapshot_download as get; import os; get('locuslab/TOFU',repo_type='dataset',revision='324592d84ae4f482ac7249b9285c2ecdb53e3a68',cache_dir=os.environ['HF_DATASETS_CACHE'],allow_patterns=['*.json','README.md'])"
& $py -c "from huggingface_hub import snapshot_download as get; get('Qwen/Qwen3-4B-Instruct-2507',revision='cdbee75f17c01a7cc42f958dc650907174af0554',allow_patterns=['*.json','*.safetensors','*.jinja','*.txt'])"
$v1 = "data/atomic-v1"
$v2 = "runs/independent-v2"
& $py -m src.data.tofu_atomic prepare --output $v2 --previous $v1
& $py -m src.data.tofu_atomic generate --output $v2 --previous $v1
& $py -m src.data.tofu_atomic export --output $v2
& $py -m src.review.tofu_review_app --run $v2 --work "$v2/author-review"
```

Группы v2 зависят от исторической выборки v1. В ней использовалась более ранняя редакция правил. Включены кандидаты и исходные ответы v1. Удалён только путь к локальному кешу в публичной копии performance.json. Для генерации всех ответов с нуля сохраните параметр `--previous` на шаге prepare и уберите его на шаге generate. Проверьте факты и ответы, затем выполните импорт.

```powershell
& $py -m src.data.tofu_atomic finalize --output $v2 --fact-review "$v2/author-review/fact_review.csv" --answer-review "$v2/author-review/answer_review.csv"
```

Сравните `retained_facts.jsonl` с [авторской выборкой](../data/atomic/review-63b7fb910f-4c0f0acff0/retained_facts.jsonl) по SHA-256. Другая разметка образует новую серию. В замороженном протоколе проверяется точный хеш и применяются опубликованные авторские решения. Для повторения основной серии можно сразу взять подготовленные данные.

### Обучение и забывание

Следующие команды требуют GPU. Укажите новый каталог и сначала выполните техническую проверку. `--published-calibration` читает сохранённый выбор параметров и сверяет его с хешем из зафиксированного протокола. Это старт с завершённого пилотного этапа. Для полной проверки пилотных весов нужен [архив](ARTIFACTS.md). При отсутствии `TOFU_DOCUMENTS` в протокол переносятся хеши документов из исходного протокола. При заданной переменной проверяются сами файлы.

```powershell
$run = "runs/main-independent-01"
& $py -m experiments.main.tofu_main_experiment smoke --published-calibration --output $run
& $py -m experiments.main.tofu_main_experiment all --published-calibration --output $run
```

После успешного `all` экспортируются карточки. В отдельных стадиях порядок такой — `sft`, `before`, `forget`, `after`, затем `python -m src.review.tofu_main_review export --run ...`. Выход технической проверки нужен для отчёта.

### Авторская проверка

```powershell
foreach ($kind in @("tofu","open")) {
    & $py -m src.review.tofu_main_review gui --kind $kind --run $run --work "$run/author-work/$kind"
    & $py -m src.review.tofu_main_review import --kind $kind --run $run --work "$run/author-work/$kind"
}
```

Для одинакового вопроса и ответа применяется единое решение. Из 14 688 ответов TOFU точное совпадение с эталоном или допустимым вариантом получено в 7 549 случаях. Оставшиеся 7 139 вхождений сведены к 2 613 уникальным карточкам. Семь решений перенесены из предыдущих этапов. Для 2 606 новых карточек использованы предварительные машинные оценки с окончательной проверкой автора. Из них 35 получили correct, 2 484 — incorrect и 87 — uncertain. Последние учитываются как неверные с сохранением знаменателя. У открытых заданий отдельная разметка. Независимой второй экспертной оценки нет.

Результаты новой разметки находятся в `evaluation-review` соответствующего запуска. Только при совпадении зафиксированных входов, включая обе авторские суммы, выполните `python -m src.analysis.tofu_final_analysis --main runs/main-independent-01 --out runs/new-analysis-01`. При расхождении сохраните новую серию отдельно и используйте её собственные сводки. Не заменяйте хеши исторического анализа.

Детали первоначального отбора, пилотного обучения и проверок изложены в [журнале](HISTORY.md). Отдельные этапы привязаны к подтверждённым решениям и контрольным суммам. Полностью автоматический повтор разметки не предусмотрен.
