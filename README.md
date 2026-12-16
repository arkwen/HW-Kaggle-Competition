# Классификация длительности поездки

Мультиклассовая классификация длительности регулярной поездки. Целевой класс:

| Класс | Длительность |
|---:|---|
| 0 | 1-19 минут |
| 1 | 20-39 минут |
| 2 | 40-180 минут |

В обучающей выборке 42 000 строк, в тестовой 18 000. Метрика соревнования: **Macro F1**.

## Решение

Ансамбль из четырёх моделей: CatBoost, CatBoost с иерархическим target encoding, LightGBM с тем же кодированием и дополнительный CatBoost на 73 признаках. Используются временные, географические и локальные признаки. Target encoding строится по 24 ключам с cross-fit на трёх фолдах.

Вероятности объединяются с весами:

$$
P_{\mathrm{base}} =
0.75P_{\mathrm{CatBoost}} +
0.10P_{\mathrm{CatBoost+TE}} +
0.15P_{\mathrm{LightGBM+TE}},
$$

$$
P_{\mathrm{final}} =
0.70P_{\mathrm{base}} +
0.30P_{\mathrm{additional}}.
$$

Результат на публичной части Kaggle: **0.75221 Public Macro F1**.

## Файлы

- [`solution.ipynb`](solution.ipynb) - подготовка данных, признаки, обучение и предсказание.
- [`submission.csv`](submission.csv) - итоговый файл отправки.
- [`REPORT.md`](REPORT.md) - описание решения и сравнение с baseline.
- `data/` - обучающая и тестовая выборки, шаблон отправки.
- `requirements.txt` - версии библиотек.

## Запуск

Python 3.12.0. Seed: `20261218`.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Откройте `solution.ipynb` из корня репозитория и выполните все ячейки. Результат сохраняется в `outputs/submission.csv`.

## Данные участника

- Курс: `2026-HSE-ML-autumn`
- Kaggle username: **Ruslan Khalikov**
