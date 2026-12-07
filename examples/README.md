# Приклади

`report_sample_a.json` і `report_sample_b.json` — **синтетичні** звіти у форматі
CAPEv2 (структура `behavior.processes[].calls[]`), складені вручну для
демонстрації формату вхідних даних і команд `observe` / `represent` / `detect`.
Вони не є звітами про реальні зразки й не містять шкідливого коду.

```bash
python -m dds observe examples/report_sample_a.json
python -m dds represent examples --out /tmp/example_tokens.pkl --jobs 1
python -m dds detect examples/report_sample_a.json --early model_early.pkl --rules rules.pkl --full model_full.pkl
```

Моделі (`model_early.pkl`, `rules.pkl`, `model_full.pkl`, `nodes.pkl`) навчаються
командою `train` на розмічених потоках токенів корпусу; у репозиторії їх немає,
як немає і звітів чи зразків (див. README, розділ «Дані»).
