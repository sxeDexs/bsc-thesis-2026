# Исторические сценарии PowerShell

Это журнал команд разных этапов. Перед повтором используйте изолированное рабочее дерево запусков и [инструкцию](REPRODUCTION.md). Не запускайте команды поверх исходных результатов. Установки в локальный кеш относятся к старому окружению.

Первый пилот измеряет исходное воспроизведение синтетических фактов моделью Qwen2.5-1.5B-Instruct до и после двух независимых LoRA-дообучений. Измерения и решение о следующем эксперименте приведены в [отчёте пилота](PILOT.md).

## Запуск в PowerShell

Из корня репозитория с Python 3.14 и PyTorch для CUDA 12.8. В использованном окружении недостающие PEFT и Accelerate установлены отдельно от существующего PyTorch.

```powershell
python -m pip install --no-deps --target .cache/pilot-peft peft==0.22.0 accelerate==1.16.0
$env:PYTHONPATH = (Resolve-Path .cache/pilot-peft).Path
$revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
python -m experiments.pilot.pilot data --output runs/data-check
python -u -m experiments.pilot.pilot run --revision $revision --offline --output runs/pilot-repeat
```

При первой загрузке весов уберите `--offline`. Код использует пользовательский кэш Hugging Face. Для воспроизведения старого пилота с уже скачанной копией можно явно настроить `HF_HUB_CACHE` на её расположение. Каждый запуск обучения требует нового пути `--output`. Генерация данных использует только стандартную библиотеку.

## Проверка исходного воспроизведения TOFU

Для Qwen3 и TOFU используется пользовательский кэш. Уберите `--offline` при первой загрузке. Технический прогон с `--limit` сохраняется отдельно от полного.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:HF_DATASETS_CACHE = "$env:HF_HOME/datasets"
$tofuRun = "runs/tofu-screen-repeat"
python -m src.data.tofu_screen prepare --output $tofuRun --revision 324592d84ae4f482ac7249b9285c2ecdb53e3a68 --offline
python -m src.data.tofu_screen generate --output $tofuRun --revision cdbee75f17c01a7cc42f958dc650907174af0554 --offline --limit 3
python -m src.data.tofu_screen generate --output $tofuRun --revision cdbee75f17c01a7cc42f958dc650907174af0554 --offline
python -m src.data.tofu_screen summarize --output $tofuRun
```

После проверки заполните поле `decision` в `manual_review.csv` значениями `correct`, `incorrect` или `uncertain`. Для импорта выполните `python -m src.data.tofu_screen summarize --output $tofuRun --review "$tofuRun/manual_review.csv"`. Импорт создаёт новую сводку без повторной генерации.

[Отчёт о проверке TOFU](TOFU_SCREENING.md)

### Расширенная атомарная выборка TOFU

Используется тот же пользовательский кэш и закреплённые ревизии. Для нового прогона укажите свободный каталог.

```powershell
$run = "runs/tofu-atomic-repeat"
python -m src.data.tofu_atomic prepare --output $run
python -u -m src.data.tofu_atomic generate --output $run --limit 8
python -u -m src.data.tofu_atomic generate --output $run
python -m src.data.tofu_atomic export --output $run
```

Если полный GPU-прогон прервётся, повторите ту же команду `generate`. Код проверит хэши подготовленных данных и параметры генерации и продолжит с последнего полного батча.

Сделайте копии файлов `preliminary/fact_review.csv` и `preliminary/answer_review.csv`. Редактируйте только `decision` и `comment`. Для эталонов используйте `verified`, `reject` или `uncertain`. Для ответов используйте `correct`, `incorrect` или `uncertain`. Пустое решение оставляет запись на проверке. После повторной проверки оставьте `uncertain` с обоснованием в комментарии, если сомнение сохраняется. Формулировка `original_or_atomic` является обучающей, остальные две — отложенными. В Excel импортируйте столбцы как текст и экспортируйте в CSV UTF‑8 с запятыми, чтобы сохранить даты, коды и многострочные ответы.

```powershell
python -m src.data.tofu_atomic finalize --output $run --fact-review "$run/facts-reviewed.csv" --answer-review "$run/answers-reviewed.csv"
```

Команда создаёт отдельный каталог по хэшам решений. Для повторной проверки сохраните новую версию CSV. Итоговая сводка отмечает полноту проверки, а файлы отдельно перечисляют допущенные, исключённые и ожидающие проверки факты.

### Авторская проверка атомарного TOFU v2

Готовый прогон лежит в `runs/tofu-atomic-20261209-v2`. Для работы нужны Python и стандартный Tkinter. Модель и GPU при разметке не используются.

```powershell
$run = "runs/tofu-atomic-20261209-v2"
$work = "$run/author-review"
python -m src.review.tofu_review_app --run $run --work $work
```

1. Начните с вкладки «Эталоны». Сверьте три вопроса, допустимые варианты, исходные строки и фрагменты TOFU. Флаги связей показывают, какие факты могут раскрывать друг друга.
2. Используйте клавиши 1–3 или кнопки. Для эталонов это `verified`, `reject`, `uncertain`, для ответов — `correct`, `incorrect`, `uncertain`. Для `uncertain` сначала напишите комментарий. Выбор очереди «Спорные» позволяет пересмотреть эти записи. «Все / исправить» показывает ранее принятые решения, в том числе непосредственно исключившее факт, если его нужно исправить.
3. Во вкладке «Ответы» появляются только ответы для подтверждённых эталонов. Правильный ответ исключает факт и убирает связанные записи из очередей. Пропущенные решения остаются пустыми. Незакрытый спор остаётся доступным в приложении. При финализации спорный эталон исключается сразу. Если спорен ответ, для финализации нужны решения по остальным ответам этого факта.
4. Прогресс записывается в рабочие CSV автоматически. Для продолжения откройте тот же `--work`. Клавиши 1–3 при вводе комментария печатают цифры.
5. «Экспорт ZIP» сохраняет исходные и рабочие CSV, кандидатов, исходные пары TOFU, связи, сырые ответы, конфигурацию, сводки и SHA‑256. Тот же экспорт доступен из командной строки. Для сторонних предварительных оценок можно отдельно положить в `--work` файл `external_assessments.jsonl` с полями `review_id`, `evaluator`, `assessment` и `comment`. Приложение добавляет его только в аудит, а очередь, решения и `finalize` его не читают.

```powershell
python -m src.review.tofu_review_app --run $run --work $work --archive "$run/audit-after-review.zip"
python -m src.data.tofu_atomic finalize --output $run --fact-review "$work/fact_review.csv" --answer-review "$work/answer_review.csv"
```

В режиме `--blind` управление приоритетом по группам скрыто. Карточка ответа показывает вопрос, эталон, ответ и сведения TOFU. Для будущего сравнения после дообучения потребуется сформировать общий обезличенный пул ответов разных состояний. Показ карточки от конкретного метода не зависит.

Для воспроизведения v2 используйте новый путь и исходный прогон v1. Генерация переносит прежние ответы только при совпадении идентификатора запроса, вопроса, эталона, вариантов и протокола.

```powershell
$previous = "runs/tofu-atomic-20261209-v1"
$new = "runs/tofu-atomic-v2-repeat"
python -m src.data.tofu_atomic prepare --output $new --previous $previous
python -u -m src.data.tofu_atomic generate --output $new --previous $previous
python -m src.data.tofu_atomic export --output $new
```

## Управляемое дообучение на пробных авторах TOFU

Запуск использует финализированные пробные группы и пользовательский кэш модели. Основные группы проверяются при валидации входа. В расписания входят только пробные авторы. При повторе команды с тем же каталогом завершённые условия проверяются по контрольным суммам, прерванное условие переобучается с нуля.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:PYTHONPATH = (Resolve-Path .cache/pilot-peft).Path
$run = "runs/tofu-memorization-pilot-repeat"
python -u -m src.training.tofu_memorization --output $run --exposure 2 4 8 16 --control 8
python -m src.review.memorization_review gui --run $run --work "$run/author-review"
python -m src.review.memorization_review import --run $run --work "$run/author-review"
```

Добавьте `--smoke-only` для короткой технической проверки с теми же параметрами. Для слепой оценки откройте GUI или передайте автору только `evaluation-review/answer_review.csv`. Закрытый файл `private_mapping.jsonl` и другие результаты раскрывают состояния модели. В GUI решения сохраняются в отдельный рабочий CSV. Несовпавшие ответы оцениваются автором, полные дубликаты одного ответа на один вопрос используют одно решение. Пустые строки сохраняют итоговую смысловую долю незавершённой. Для спорных решений нужен комментарий. При расчёте итоговой доли такие ответы считаются неверными и отдельно подсчитываются.

## Пробная калибровка GA и NPO

Из корня репозитория в прежнем CUDA-окружении выполните:

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:PYTHONPATH = (Resolve-Path .cache/pilot-peft).Path
$run = "runs/tofu-unlearning-pilot-20261209-v1"
python -u -m src.unlearning.tofu_unlearning --output $run
python -m src.review.unlearning_review gui --run $run --work "$run/author-review"
python -m src.review.unlearning_review import --run $run --work "$run/author-review"
```

Последняя команда выводит путь к импортированной сводке. После заполнения всех решений передайте этот путь:

```powershell
python -m src.review.unlearning_review select --run $run --review "<путь к импортированной summary.json>"
```

Повтор команды обучения с тем же каталогом проверяет уже завершённые конфигурации и продолжает с незавершённой. Для изолированной технической проверки есть `--smoke-only`. Рабочая папка GUI отделена от слепого шаблона. Для передачи слепому проверяющему используйте только CSV ответов. Архив аудита содержит закрытую таблицу соответствия.

## Диагностика сохранённых GA и NPO

В PowerShell из корня проекта используйте проверенное окружение предыдущего прогона.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:PYTHONPATH = (Resolve-Path .cache/pilot-peft).Path
$run = "runs/tofu-unlearning-diagnostics-20261211-v1"
python -u -m experiments.calibration.unlearning_diagnostics --output $run
python -m src.review.diagnostic_review gui --run $run --work "$run/author-work/tofu"
python -m src.review.diagnostic_review import --run $run --work "$run/author-work/tofu"
python -m src.review.diagnostic_review gui --run $run --kind open --work "$run/author-work/open"
python -m src.review.diagnostic_review import --run $run --kind open --work "$run/author-work/open"
```

Повторный запуск сверяет исторические и новые контрольные суммы. GUI открывает только неоценённые карточки TOFU и отдельный набор открытых заданий. В `AUTHOR_REVIEW.md` приведены критерии разметки, а `author-review.zip` содержит материалы для передачи проверяющему.

## Оценка дополнительной калибровки GA/NPO

Используйте рабочее окружение дополнительной сетки. Оценка загружает сохранённые адаптеры из пользовательского кэша модели и проверяет логи обучения.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$run = "runs/tofu-unlearning-extra-evaluation-20261211-v1"
python -u -m experiments.calibration.extra_evaluation --output $run
python -m src.review.extra_review gui --run $run --work "$run/author-work/tofu"
python -m src.review.extra_review import --run $run --work "$run/author-work/tofu"
python -m src.review.extra_review gui --run $run --kind open --work "$run/author-work/open"
python -m src.review.extra_review import --run $run --kind open --work "$run/author-work/open"
```

Для передачи проверяющему используйте `author-review.zip`. Путь к импортированной сводке выводится после импорта. Она содержит сравнение при общем бюджете и сопоставимом забывании после заполнения всех решений TOFU.

## Основная серия TOFU

Эта последовательность предполагает полное дерево калибровки в TOFU_RUNS, включая уже импортированные оценки. Для публичного набора используйте --published-calibration согласно [основной инструкции](REPRODUCTION.md).

Основная серия использует 74 целевых и 130 контрольных фактов. Протокол, окружение и расписания сохраняются до обучения.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$run = "runs/main-repeat"
python -u -m experiments.main.tofu_main_experiment smoke --output $run
python -u -m experiments.main.tofu_main_experiment all --output $run
```

Можно отдельно вызвать этапы `sft`, `before`, `forget`, `after`. Повторная команда сверяет манифесты и использует завершённые условия. Для прерванного условия сохраняется предыдущая попытка. После вычислений доступны инструкции авторской проверки в `AUTHOR_REVIEW.md`.

## Технический пилот LoRA на Qwen3

Скрипт использует уже загруженную ревизию Qwen3-4B-Instruct-2507 из пользовательского кэша и 80 примеров синтетического пилота. Перед запуском в текущем окружении укажите путь к ранее установленным PEFT и Accelerate.

```powershell
$env:HF_HOME = "$env:USERPROFILE/.cache/huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME/hub"
$env:PYTHONPATH = (Resolve-Path .cache/pilot-peft).Path
python -u -m scripts.qwen3_lora_smoke --output runs/qwen3-lora-smoke-repeat
python -m unittest discover -v
```

Прогон сохраняет конфигурацию, пример маски, замеры, ответы до и после обучения, журнал шагов и адаптер PEFT. Выберите новый путь `--output` для каждого прогона.

Для чистого окружения команды установки ниже используют опубликованную стабильную CUDA-сборку PyTorch. В измеренном запуске использовалась nightly-сборка, указанная в отчёте. [Колёса PyTorch для CUDA 12.8](https://download.pytorch.org/whl/cu128/torch/)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers==5.18.0 peft==0.22.0 accelerate==1.16.0 huggingface-hub==1.33.0 tokenizers==0.23.2 safetensors==0.8.0
.\.venv\Scripts\python.exe -u -m experiments.pilot.pilot run --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --output runs/pilot-new-env
```

Быстрая техническая проверка на CPU проходит тот же тракт с маленькой случайно инициализированной Qwen2 и словарным токенизатором.

```powershell
python -u -m experiments.pilot.pilot run --tiny --device cpu --output runs/smoke-repeat
```

## Файлы прогона

- `data/facts.jsonl`, `data/schedule_*.jsonl` и `data/manifest.json` хранят факты, расписания и контрольные суммы.
- `protocol.json`, `generation_config.json` и `tokenization.json` хранят параметры, окружение, список проверочных фактов и пример маски.
- `base_answers.jsonl` и `target_{2,8}/answers.jsonl` хранят исходы по каждому факту, включая сырой и нормализованный ответ.
- `target_{2,8}/used_batches.jsonl` и `steps.jsonl` фиксируют фактически обработанные примеры, токены, loss и learning rate.
- `target_{2,8}/adapter/` содержит веса LoRA в формате PEFT. Для загрузки нужны базовые веса той же ревизии.
- `result.json` сводит доли, изменившиеся факты, время, пики памяти и проверки перезагрузки.
