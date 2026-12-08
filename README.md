# Расчёт ВЧ-поля ПЛМ-М

Рабочий режим по умолчанию задаёт `config.yaml`. Частота 10 МГц, азимутальная гармоника +1, сетка 240×800. Расчёт использует три комплексные компоненты электрического поля в цилиндрических координатах. Магнитное ВЧ-поле восстанавливается по закону Фарадея. Соглашение о фазе: exp(+iωt + imφ − ikz z).

## Запуск в Windows PowerShell

Из каталога репозитория в действующем окружении Python:

```powershell
python -m pip install -r requirements.txt
python run_all.py --dry-run
python run_all.py
```

Данные появятся в `results_plmm_10MHz/f10.0MHz_m1/`. В `fields.npz` записаны комплексные компоненты полей и координаты в СИ. `energy_budget.json` содержит баланс мощности, `wave_analysis.json` — результат фазового анализа, `radial_solver.json` — критерии отбора собственных мод. Ключ `--resume` позволяет повторно использовать сохранённый успешный расчёт при совпадении контрольной суммы. При новом расчёте существующий каталог случая переносится в соседний каталог с суффиксом `_previous`.

Для анализа сеточной чувствительности собственного решения и повторной обработки рассчитанного поля:

```powershell
python radial_recheck.py --config config.yaml --nr 240 300 360
python postprocess.py results_plmm_10MHz/f10.0MHz_m1
```

Код выхода 2 у `radial_recheck.py` означает, что на одной из выбранных сеток отсутствует прошедший отбор кандидат. Сводка сохраняется в `results_radial_recheck/radial_recheck.json`.

`main.py` выполняет отдельный расчёт с моделированием сигнала зонда. `probe_optimization.py` использует архивы полей скана и настройки `probe_optimization.yaml`. Перед подбором экспериментального зонда задайте параметры цепи и шкалу сигнала. Измеренную передаточную характеристику можно использовать при моделировании отклика готового зонда. Измеренная матрица применима к конкретному зонду. Оптимизатор варьирует целые числа витков и площади для заданных параметров цепи и шума. При изменении конструкции сопротивления и индуктивности требуют отдельной оценки. Для необязательного экспорта в HDF5 дополнительно установите `h5py`.

## Геометрия и нормировка

- Радиус плазмы 35 мм принят как оценка. Подтверждён внутренний диаметр соленоида 170 мм. Радиус 85 мм используется для эквивалентной тонкой обмотки. Секции занимают 0–284 и 324–608 мм.
- Антенна представлена идеализированной замкнутой правой полувинтовой парой на радиусе 40 мм во второй секции соленоида, у правого торца: область источника по оси z=508–608 мм. Геометрическая правизна винтовой линии сохранена; осевой ток направлен к -z — от правого края влево. Направление тока задаётся отдельно параметром `antenna.axial_direction` (+1 для +z, -1 для -z). Параметр амплитуды источника задаётся в А/м². Для одной гармоники мощность пропорциональна квадрату этой амплитуды.
- Для анализа волны слева от антенны, установленной у правого торца, задайте `solver.kz_fit_side: left`; для анализа справа используйте `right` (значение по умолчанию). Это выбирает область наблюдения, но не навязывает знак волнового числа и не доказывает направление переноса энергии: знак фазы и осевой поток Пойнтинга нужно проверять отдельно.
- Рабочее предположение для газа — однозарядный аргон. Пиковая электронная плотность 10¹⁸ м⁻³, параболический радиальный профиль и частота электронных столкновений 10⁷ с⁻¹ заданы как модельные параметры. В этой конфигурации вне плазмы задан вакуум. Размеры и материал стенки трубки требуют уточнения по установке.
- Восемь магнитов размером 18×18×608 мм входят в модель постоянного поля. Для расчёта одной гармоники используется азимутальное среднее. Полярности и координаты магнитов приняты ориентировочно. При симметричном чередовании полярности усреднение подавляет мультипольное поле. Масштаб поля соленоида задаётся средним 30 мТл в центральном интервале.
- На торцах и снаружи радиальной области используются слои пассивной проводимости с металлическим завершением. Физический баланс исключает эти слои. Полоса радиального поглотителя в полевой и локальной спектральной задачах имеет одинаковую толщину.

## Интерпретация результатов

Для режима по умолчанию интеграл поглощения при расчётной амплитуде составляет около 12,39 пВт. При смене сетки с 180×560 на 240×800 этот интеграл меняется примерно на 1,2 %. Суммарная мощность под антенной составляет около 76 % всего поглощения в физическом объёме. Узкий краевой максимум более чувствителен к сетке. Абсолютный ток установки, уровень ВЧ-поля, отношение сигнал/шум реального зонда и мощность реального разряда требуют калибровки.

Кандидат в локальной спектральной задаче и волновое число возбуждённого антенной поля выводятся отдельно. Результат одномодового фазового анализа для этого режима отклонён. Уровень порядка 0,04 периода и максимальная доля энергии ранга один около 0,77 при пороге 0,85 ограничивают интерпретацию. Длина распространяющейся волны и её коэффициент затухания в ПЛМ-М остаются неопределёнными.

Тестовые сценарии и прежние конфигурации доступны в истории проекта, в коммите `c3498ca24658e3f5117bd5248ef3ccb728d032c7`.


## Cold-plasma Re(P)=0 dielectric-transition audit

The local cold Stix model can contain a radial transition where the real part of
the parallel dielectric element P crosses zero. For a parabolic density profile
that crossing can occur extremely close to the plasma edge. A converged linear
solve does not establish that this layer is spatially resolved.

The preflight stage now estimates the critical density, Re(P)=0 radius and
local density scale length for every configured frequency when an analytic
density profile is used. It warns if fewer than
`solver.cold_resonance_min_cells` cells resolve that scale (default: 6).
This is a resolution warning, not a warm-plasma correction: T_e is not used to
regularize the cold model, and the warning does not make the fields physical.

Radial field, magnetic-field and eigenmode profile plots now omit the radial
absorbing layer so that absorber-edge features are not presented as physical
plasma profiles. The plasma edge is marked on the field maps.


## Discrete RF-source continuity diagnostic

The RF source divergence check now uses the same negative-transpose derivative
operators as the Maxwell curl pair. The previous diagnostic used
`numpy.gradient`, which is a different stencil from the compatible closed
half-helix source construction and could report a nonzero divergence for a
source that is charge-conserving in the solver's discrete equations.

The revised quantity is still `||div J||/||J||` and has units of inverse
length. It is a discrete compatibility check, not a proof that the idealized
antenna matches the physical feed, sheath, conductor impedance or voltage
distribution.


## Limits of the PLM-M magnetic and probe models

The 2-D RF solver retains only an axisymmetric equilibrium magnetic field and
solves one azimuthal RF harmonic at a time. It cannot represent the discrete
3-D cusp field or coupling between azimuthal harmonics caused by the magnets.
For the configured eight equally spaced magnets with alternating polarities,
the axisymmetric (m=0) average of the magnet contribution cancels by symmetry.
The 2-D calculation therefore does not include that discrete magnet field;
the normalized solenoid field remains the principal equilibrium contribution.
A measured axisymmetric field map can support an axisymmetric approximation,
but retaining the discrete cusp requires a 3-D or coupled-harmonic RF solver.

The current magnet field is represented by axial point-dipole segments, not
uniformly magnetized finite rectangular prisms. Since the assumed magnet inner
face is close to the plasma edge, this approximation is not validated for
near-field gradients. Use measured B(r,z) data or a finite-volume cuboid
magnet model before interpreting the edge field.

The default `main.py` probe scan uses one scalar `MagneticProbe` transfer
function separately on each magnetic-field component. The separate
`ThreeAxisProbe` model supports per-axis electrical parameters, orientation,
cross-talk and a measured transfer matrix, but it must be enabled explicitly
with `probe_3axis.enabled: true`. The probe optimizer uses idealized loop
geometry and a configurable noise level; absolute voltages and SNR are not
experimental predictions until the antenna current/feed and probe transfer
matrix are calibrated.

The radial eigenmode calculation is a local slice at
`solver.dispersion_z_m`. For an axially varying magnetic field it is not a
global propagation solution; local modes should be evaluated at several z
positions and compared with the driven 2-D field.


## Discrete Maxwell operator checks

The cylindrical curl discretization is tested for two algebraic properties on
the physical (unstretched) grid: the discrete curl pair is a weighted
Hermitian-adjoint pair under the cylindrical volume metric, and the compatible
discrete divergence of the discrete curl is zero to round-off. These tests
check operator consistency; they do not establish convergence to the continuum
solution, correctness of the physical boundary conditions, or validity of the
cold-plasma equilibrium.
