# Перенос файлов и связи модулей

В списке импортов используются исходные имена модулей. Пути в конце документа отсчитываются от корня репозитория.

## Внутренние импорты до перемещения

- diagnostic_review.py → memorization_review, pilot_data, tofu_atomic, tofu_memorization, tofu_review_app, tofu_screen, tofu_unlearning, unlearning_diagnostics, unlearning_review
- extra_evaluation.py → extra_review, pilot, tofu_memorization, tofu_screen, tofu_unlearning, unlearning_diagnostics
- extra_review.py → diagnostic_review, extra_evaluation, memorization_review, pilot_data, tofu_atomic, tofu_memorization, tofu_review_app, tofu_screen, unlearning_diagnostics, unlearning_review
- memorization_review.py → pilot_data, tofu_atomic, tofu_memorization, tofu_review_app, tofu_screen
- pilot.py → pilot_data
- pilot_data.py → внутренних импортов нет
- qwen3_lora_smoke.py → pilot, pilot_data, tofu_screen
- test_extra_review.py → extra_review, memorization_review, tofu_atomic, tofu_screen
- test_pilot.py → pilot
- test_tofu_atomic.py → tofu_atomic
- test_tofu_final_analysis.py → tofu_final_analysis
- test_tofu_main.py → memorization_review, tofu_atomic, tofu_main_experiment, tofu_main_review, tofu_review_app
- test_tofu_memorization.py → memorization_review, pilot, pilot_data, tofu_atomic, tofu_memorization, tofu_screen
- test_tofu_review_app.py → pilot_data, tofu_atomic, tofu_review_app, tofu_screen
- test_tofu_screen.py → pilot_data, tofu_screen
- test_tofu_unlearning.py → pilot, tofu_unlearning, unlearning_review
- test_unlearning_diagnostics.py → diagnostic_review, memorization_review, pilot, tofu_atomic, tofu_memorization, tofu_unlearning, unlearning_diagnostics, unlearning_review
- tofu_atomic.py → pilot_data, qwen3_lora_smoke, tofu_screen
- tofu_final_analysis.py → tofu_final_report
- tofu_final_report.py → tofu_final_analysis
- tofu_main_experiment.py → extra_evaluation, extra_review, memorization_review, pilot, pilot_data, tofu_main_review, tofu_memorization, tofu_screen, tofu_unlearning, unlearning_diagnostics
- tofu_main_review.py → diagnostic_review, extra_evaluation, extra_review, memorization_review, tofu_atomic, tofu_main_experiment, tofu_memorization, tofu_review_app, tofu_screen, unlearning_review
- tofu_memorization.py → memorization_review, pilot, pilot_data, qwen3_lora_smoke, tofu_atomic, tofu_screen
- tofu_review_app.py → tofu_atomic, tofu_screen
- tofu_screen.py → pilot, pilot_data
- tofu_unlearning.py → memorization_review, pilot, pilot_data, qwen3_lora_smoke, tofu_atomic, tofu_memorization, tofu_screen, unlearning_review
- unlearning_diagnostics.py → diagnostic_review, memorization_review, pilot, pilot_data, tofu_atomic, tofu_memorization, tofu_screen, tofu_unlearning, unlearning_review
- unlearning_review.py → memorization_review, pilot_data, tofu_atomic, tofu_memorization, tofu_review_app, tofu_screen, tofu_unlearning

## Перемещения и адаптация импортов

- diagnostic_review.py → src/review/diagnostic_review.py
- extra_evaluation.py → experiments/calibration/extra_evaluation.py
- extra_review.py → src/review/extra_review.py
- memorization_review.py → src/review/memorization_review.py
- pilot.py → experiments/pilot/pilot.py
- pilot_data.py → src/data/pilot_data.py
- qwen3_lora_smoke.py → scripts/qwen3_lora_smoke.py
- test_extra_review.py → tests/test_extra_review.py
- test_pilot.py → tests/test_pilot.py
- test_tofu_atomic.py → tests/test_tofu_atomic.py
- test_tofu_final_analysis.py → tests/test_tofu_final_analysis.py
- test_tofu_main.py → tests/test_tofu_main.py
- test_tofu_memorization.py → tests/test_tofu_memorization.py
- test_tofu_review_app.py → tests/test_tofu_review_app.py
- test_tofu_screen.py → tests/test_tofu_screen.py
- test_tofu_unlearning.py → tests/test_tofu_unlearning.py
- test_unlearning_diagnostics.py → tests/test_unlearning_diagnostics.py
- tofu_atomic.py → src/data/tofu_atomic.py
- tofu_final_analysis.py → src/analysis/tofu_final_analysis.py
- tofu_final_report.py → src/analysis/tofu_final_report.py
- tofu_main_experiment.py → experiments/main/tofu_main_experiment.py
- tofu_main_review.py → src/review/tofu_main_review.py
- tofu_memorization.py → src/training/tofu_memorization.py
- tofu_review_app.py → src/review/tofu_review_app.py
- tofu_screen.py → src/data/tofu_screen.py
- tofu_unlearning.py → src/unlearning/tofu_unlearning.py
- unlearning_diagnostics.py → experiments/calibration/unlearning_diagnostics.py
- unlearning_review.py → src/review/unlearning_review.py
- PILOT.md → docs/PILOT.md
- TOFU_SCREENING.md → docs/TOFU_SCREENING.md
