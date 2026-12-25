# Переход на запуск модулей

Из корня проекта. Параметры передаются после имени модуля. У вспомогательных библиотек нет собственного CLI.

| Ранее | Теперь |
|---|---|
| `python diagnostic_review.py` | `python -m src.review.diagnostic_review` |
| `python extra_evaluation.py` | `python -m experiments.calibration.extra_evaluation` |
| `python extra_review.py` | `python -m src.review.extra_review` |
| `python memorization_review.py` | `python -m src.review.memorization_review` |
| `python pilot.py` | `python -m experiments.pilot.pilot` |
| `python pilot_data.py` | Импорт `src.data.pilot_data` |
| `python qwen3_lora_smoke.py` | `python -m scripts.qwen3_lora_smoke` |
| `python tofu_atomic.py` | `python -m src.data.tofu_atomic` |
| `python tofu_final_analysis.py` | `python -m src.analysis.tofu_final_analysis` |
| `python tofu_final_report.py` | Импорт `src.analysis.tofu_final_report` |
| `python tofu_main_experiment.py` | `python -m experiments.main.tofu_main_experiment` |
| `python tofu_main_review.py` | `python -m src.review.tofu_main_review` |
| `python tofu_memorization.py` | `python -m src.training.tofu_memorization` |
| `python tofu_review_app.py` | `python -m src.review.tofu_review_app` |
| `python tofu_screen.py` | `python -m src.data.tofu_screen` |
| `python tofu_unlearning.py` | `python -m src.unlearning.tofu_unlearning` |
| `python unlearning_diagnostics.py` | `python -m experiments.calibration.unlearning_diagnostics` |
| `python unlearning_review.py` | `python -m src.review.unlearning_review` |

Тесты запускаются командой `python -m unittest discover -s tests`.
