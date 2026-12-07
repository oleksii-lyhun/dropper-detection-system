# Dropper Detection System — програмне забезпечення системи виявлення зловмисних дроперів

Програмне забезпечення, розроблене в дисертації **«Методи та засоби виявлення
зловмисних дроперів у комп'ютерних системах»** (О. О. Лигун, Хмельницький
національний університет, 2027). Репозиторій містить реалізацію всіх п'яти
підсистем системи виявлення Ψ = (M_mon, M_beh, M_cls, M_pat, M_net), єдиний
консольний інтерфейс для режимів навчання та застосування, оцінювальний
протокол розділу 4, переліки корпусу з контрольними сумами, зафіксовані
розбиття даних і канонічні результати прогонів.

*Software developed for the PhD thesis “Methods and means of detecting
malicious droppers in computer systems” (Oleksii Lyhun, Khmelnytskyi National
University, 2027): the five subsystems of the detection system, a single
command-line interface for the training and application modes, the evaluation
protocol of chapter 4, corpus manifests, frozen data splits and canonical
results. No malware samples or sandbox reports are distributed.*

## Склад системи

| Підсистема (формула 2.38) | Пакет | Що робить | Підрозділи |
|---|---|---|---|
| M_mon — динамічне спостереження | `dds/mon/` | звіт пісочниці CAPEv2 → упорядкований журнал записів подій одного виконання; подання зразків у пісочницю (`dropper_gat/submit_cape.py`, доступ лише через змінні середовища) | 2.2 |
| M_beh — поведінкове подання | `dds/beh/` | токени «категорія виклику – предикат аргументу» (`tokens.py`, `paths.py`), початковий фрагмент з перших K викликів (`prologue.py`), орієнтований граф викликів (`graph.py` → `dropper_gat/graphs.py`) | 2.2, 3.2, 3.3 |
| M_cls — класифікація з утриманням | `dds/cls/` | оцінювач за початковим фрагментом із добором K і калібруванням порога за обмеженням частки хибнопозитивних рішень; опорний оцінювач повної послідовності (засіб поглибленого аналізу); рішення {0, 1, ⊥} | 3.2, 4.2 |
| M_pat — формування й зберігання правил | `dds/pat/` | пошук послідовнісних правил з обмеженням розривів, допуск за підтримкою, представленістю в групах споріднених реалізацій і специфічністю щодо двох негативних підкласів, добір за приростом покриття, оцінювач спрацювань, поріг θ_R, каскад із поглибленим аналізом (алгоритм 3.4) | 3.3, 4.2 |
| M_net — розподілений обмін | `dds/net/` | вузли на власних частках даних, довіра за прихованими контрольними програмами, утримання, відсторонення, зважене об'єднання оцінок; перевірка одержаних правил на розмічених даних отримувача (межі Вілсона) | 3.4, 4.3 |

Пакети `dds/*` є тонким шаром над кодом методів і не дублюють його:

- `src/method_e_early/`, `src/method_a_seqrules/`, `src/method_b_trustnet/` —
  методи раннього виявлення, формування правил і розподіленого виявлення
  разом з їхніми оцінювальними сценаріями (`run.py`, `run_r3.py`, `criteria.py`);
- `src/common/` — спільний протокол: знімки даних (`snapshot.py`), зафіксовані
  розбиття без спільних груп споріднених реалізацій (`folds.py`), словник
  токенів (`features.py`), спільна робоча точка (`operating_point.py`),
  показники та парні перевірки Надо–Бенжіо, Вілкоксона, Бонферроні
  (`metrics.py`, `stats.py`);
- `src/method_c_winmil/`, `src/method_d_repr/`, `src/analysis/` — допоміжні
  дослідження (виявлення за вікнами, панель представлень, час до K викликів,
  імітація пулу віртуальних машин пісочниці);
- `dropper_gat/` — пакет першого покоління (початковий набір з 2004 програм):
  розбір звітів, графи викликів, графова модель з увагою, опорні
  класифікатори, парний дослід з пакуванням UPX, збір корпусу.

## Встановлення

Python 3.11+ (результати одержано з 3.13; версії бібліотек — `ENVIRONMENT.txt`).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m dds --help
python -m pytest -q tests        # потрібен pytest
```

Усі команди виконуються з кореня репозиторію.

## Режим навчання

```bash
# M_beh: потоки токенів зі звітів CAPEv2 (каталоги *.json); звірка з переліком корпусу
python -m dds represent reports/dropper reports/benign reports/malware_other --out data/tokens.pkl --jobs 8
python -m dds represent --out data/tokens.pkl --verify data/frozen_run_meta_v3.csv

# M_cls: оцінювач за початковим фрагментом (K добирається серед 16…256) і оцінювач повної послідовності
python -m dds train early --tokens data/tokens.pkl --labels data/labels_v3.csv --meta data/frozen_run_meta_v3.csv --out models/early.pkl
python -m dds train full  --tokens data/tokens.pkl --labels data/labels_v3.csv --meta data/frozen_run_meta_v3.csv --out models/full.pkl

# M_pat: бібліотека правил з порогом θ_R і переносним поданням для обміну
python -m dds train rules --tokens data/tokens.pkl --labels data/labels_v3.csv --meta data/frozen_run_meta_v3.csv --out models/rules.pkl --export models/rules.json

# M_net: вузли, довіра, поріг об'єднаної оцінки (імітація в одному процесі)
python -m dds train nodes --tokens data/tokens.pkl --labels data/labels_v3.csv --meta data/frozen_run_meta_v3.csv --out models/nodes.pkl --scenario family --k-comp 1
```

Розмітка — CSV з колонками `sha256,label[,family]`, де `label` ∈ {dropper,
benign, malware_other}; групи споріднених реалізацій (`family`) беруться з
переліку корпусу (`--meta`) і використовуються лише для поділу даних, не як
ознаки. Поріг кожного оцінювача калібрується на налаштувальній частині без
спільних груп з навчальною за обмеженням частки хибнопозитивних рішень
(`--target-fpr`, типово 0,10).

## Режим застосування

```bash
# M_mon: журнал записів за звітом
python -m dds observe report.json --head 20 --journal journal.jsonl

# рішення для одного звіту: правила -> каскад (|Q - θ_R| < Δ -> поглиблений аналіз) -> ранній оцінювач -> мережа вузлів
python -m dds detect report.json --rules models/rules.pkl --full models/full.pkl --delta 0.2 --early models/early.pkl --nodes models/nodes.pkl
```

Відповідь — JSON з результатом кожного задіяного засобу та підсумковим
рішенням. Ранній оцінювач повертає ⊥, якщо спостережено менше ніж K викликів і
спостереження не завершено (`--final` знімає це обмеження); мережа вузлів
повертає ⊥, якщо всі вузли утримались.

## Обмін правилами між вузлами

```bash
# вузол-отримувач перевіряє одержану бібліотеку на власних розмічених даних
python -m dds exchange --received models/rules_from_node_B.json --tokens data/tokens.pkl --labels data/labels_v3.csv --out exchange_report.json
```

Кожне правило дістає стан *accepted / rejected / deferred / incompatible* за
однобічними межами Вілсона для специфічності на легітимних програмах і на
іншому зловмисному ПЗ отримувача; за недостатньої кількості негативних
програм рішення відкладається.

## Оцінювальний протокол розділу 4

```bash
SNAPSHOT=v3 python -m dds evaluate early -- --run-id e_v3
SNAPSHOT=v3 python -m dds evaluate rules -- --run-id aprime_v3 --variants full_L --jobs 8
SNAPSHOT=v3 python -m dds evaluate trust -- --run-id trust3 --alpha-eta 0.05
SNAPSHOT=v3 python -m dds evaluate rule-exchange -- --run-id b2_v3 --alpha-kappa 0.05 --delta-kappa 0.05 --min-benign 20 --min-other-malware 20
```

Серії викликають канонічні сценарії методів без змін і пишуть результати у
`runs/repair/<метод>/<run_id>/`. Знімок даних задає змінна `SNAPSHOT`
(`src/common/snapshot.py`): v3 — основний набір з 2432 програм, 25 розбиттів
без спільних груп споріднених реалізацій; v4 — додаткова серія з 700 програм.
Протокол порівняння: поріг на налаштувальній частині за обмеженням частки
хибнопозитивних рішень 0,10, парний t-критерій з поправкою Надо–Бенжіо.

## Дані та результати

- `data/` — переліки корпусу з SHA-256, класом і групою споріднених реалізацій
  (`corpus_manifest_v3.csv`, `dataset_manifest.csv`, `dataset_v4.csv`),
  розмітка (`labels_*.csv`), зафіксовані розбиття (`folds_v2/v3/v4.json`) та
  їхнє походження (`frozen_run_meta*.csv`).
- `results/` — канонічні прогони, з яких сформовано таблиці розділу 4 і
  додатка В дисертації: `e_v3_final/`, `e_v4/` (раннє виявлення),
  `aprime_v3/`, `cascade_v3/`, `rf_full_v3/` (правила, каскад, опорний
  оцінювач), `trust3_rerun/`, `rule_exchange_b2_v3/` (розподілене виявлення),
  `upx_paired/` (парний дослід з пакуванням), `gat_vs_rf_2004/` (початковий
  набір), `appendix_B_tables/`.
- Виконувані файли зразків і звіти CAPEv2 (близько 16 ГБ) не розповсюджуються.
  Кожну програму ідентифікує SHA-256; зразки можна одержати у відкритих
  сховищах зловмисного ПЗ за контрольною сумою, звіти — виконанням у CAPEv2
  2.5 (KVM/QEMU, гостьова Windows, вікно спостереження 180 с, без мережі для
  основного набору). Команда `represent --verify` звіряє довжини одержаних
  послідовностей з `trace_len` переліку.

Кодування подій (сім категорій дій і предикати над аргументами) зафіксовано у
`src/common/features.py` і реалізовано в `dds/beh/tokens.py`; воно відповідає
додатку дисертації з кодами категорій та умов. Потоки знімка v3p2 побудовано
саме цим кодуванням.

## Межі реалізації

- Спостереження виконується пісочницею CAPEv2; підсистема M_mon обробляє її
  звіти і не є агентом на робочій станції.
- Підсистема M_net імітує вузли в одному процесі: частки даних, довіра,
  утримання, відсторонення й перевірка правил відтворені повністю, мережний
  транспорт між вузлами — ні.
- Це експериментальні програмні засоби для перевірки методів дисертації, а не
  продукт для розгортання. Усі числа розділу 4 одержано сценаріями
  `evaluate`; команди `train`/`detect` будують одну модель для застосування і
  не змінюють цих результатів.

## Ліцензія

MIT (див. `LICENSE`). Автор — Олексій Лигун.
