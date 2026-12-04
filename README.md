# helicon_solver

FDFD-расчёт геликонных волн и радиальных собственных мод для ПЛМ-М.

## Быстрый запуск на ПК

```powershell
git pull
python -m pip install -r requirements.txt
copy config.yaml config_local.yaml
python run_all.py --config config_local.yaml --frequencies 5 7.5 9.8 12 15
```

Для CUDA установите CuPy и используйте `config_cuda.yaml`:

```powershell
python -m pip install cupy-cuda12x
copy config_cuda.yaml config_cuda_local.yaml
python run_all.py --config config_cuda_local.yaml --frequencies 5 7.5 9.8 12 15
```

Поле магнитной системы рассчитывается с учётом восьми магнитов длиной 0,608 м и квадратным сечением 0,018 м. Две секции соленоида задаются в `config.yaml`.

2-D FDFD использует осесимметричное усреднение дискретного поля каспов. Поле без усреднения рассчитывается отдельно:

```powershell
python magnetic_3d.py --config config.yaml
```

Параметры с отметкой `provisional` требуют замены измеренными координатами, токами, полярностями и размерами установки.

Антенна ПЛМ-М в базовой конфигурации задаётся как правая двухпроводная полувинтовая распределённая токовая модель:

```yaml
antenna:
  type: right_half_helix_two_arm
  active_length_m: 0.09
  turns: 0.5
  handedness: right
  arm_count: 2
  feed_leads:
    enabled: true
    length_m: 0.020915
  enforce_current_continuity: true
```

Параметр `handedness` меняет знак азимутальной компоненты эквивалентного тока. Для двух противоположных плеч используется фазовый сдвиг π, поэтому источник преимущественно возбуждает нечётные азимутальные гармоники. Питающие проводники учитываются как сглаженные осевые участки эквивалентного источника. Отдельными трёхмерными телами они не моделируются.

Графики Poynting и поглощённой мощности исключают радиальный и осевой PML. Для контроля переноса энергии по сечению используется `HeliconSolver.physical_poynting_power(z_m)`.
При построении эквивалентного источника рассчитывается диагностический показатель `normalized div(J)`, а для двухпроводной антенны доступна радиальная корректировка тока, обеспечивающая более согласованное выполнение уравнения непрерывности.

## Итерационный подбор зонда

Сначала запустите расчёт с сохранением `fields.npz`:

```powershell
python run_all.py --config config.yaml
```

После этого выполните подбор трёхкомпонентного зонда:

```powershell
python probe_optimization.py --config probe_optimization.yaml
```

Результаты появятся в `probe_optimization_results`.

В `probe_optimization.yaml` можно задавать диапазоны неопределённости поля и шума. Оптимизатор выбирает конфигурацию по худшему сценарию, а также перебирает ориентацию трёхосевого зонда.

Проверка сеточной сходимости радиальной моды:

```powershell
python convergence.py --config config.yaml --grids 50x400 75x600 100x800 --frequency 9.8 --mode 1 --eigen-only --output convergence_m1.csv
```

Итоговую моду следует использовать только при `radial_grid_resolved=true` и `convergence_accepted=true`.

Для подгонки магнитной модели по измеренному CSV-файлу используйте колонки `r_m`, `z_m`, `B_r_T`, `B_z_T` и `sigma_B_T`:

```powershell
python field_calibration.py --config config.yaml --measurements data/plmm_field.csv --output-config config_calibrated.yaml --report field_calibration_report.json
```

Параметры подгонки добавляются в секцию `field_calibration.parameters` конфигурации. Каждый элемент содержит путь YAML, начальное значение и границы `lower`, `upper`.


## Проверка фазового фита и интегрирования соленоида

Последний этап описан в [PHASE_ANALYSIS.md](PHASE_ANALYSIS.md): быстрый пересчёт архивов, исправленная квадратура соленоида и контрольные конфиги 10 МГц, 200 × 800. Фазовый фит реального контрольного поля пока отклонён; успешное решение системы не означает установленную физическую дисперсию.
