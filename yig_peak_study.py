"""Спектры ЖИГ по полю и температуре и проверка фазовых назначений."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar

from angular_modes import phase_spectrum, turning_intervals, turning_lengths
from new_exp.archive import extract_rar
from new_exp.measurements import COLD_TRAIN, OLD, dips, load_run, sweep_candidates
from new_exp.spectra import DispersionTable, REFERENCE_SCALE
from yig_fmr import fmr_center_frequency
from yukawa import YukawaDisk


def load_survey(directory=None):
    """Прочитать спектры и проследить ветви, начиная с холодного среза при 4000 Э."""
    if directory is None:
        with TemporaryDirectory(prefix="yig-peak-survey-") as temporary:
            extract_rar(Path("data/YIG S21(H,T) main.rar"), Path(temporary))
            return load_survey(temporary)
    paths = sorted(Path(directory).glob("s21(H)_*.pickle"))
    if not paths:
        raise FileNotFoundError(f"В {directory} нет температурных файлов s21(H).")
    runs = {path.name: load_run(path) for path in [*paths, Path("data") / OLD]}
    cold = runs[COLD_TRAIN]
    i = field_index(cold, 4000)
    first, candidates, _ = sweep_candidates(cold)
    seed = candidates[i][:4, 0] - first[i, 0]
    if seed.size != 4 or not np.isfinite(seed).all():
        raise ValueError("На холодном срезе при 4000 Э нужны четыре опорных минимума.")
    reference = seed.copy()
    temperatures = sorted((name for name in runs if name not in (OLD, COLD_TRAIN)),
                          key=lambda name: np.median(runs[name]["temperature"]))
    for name in (COLD_TRAIN, *temperatures, OLD):
        run = runs[name]
        if name == OLD:
            seed = reference
        peaks, crossing = track_group(run, seed)
        runs[name] = run | {"peaks": peaks, "crossing": crossing}
        at_reference = peaks[field_index(run, 4000), :, 0]
        offsets = at_reference[1:] - at_reference[0]
        seed = np.where(np.isfinite(offsets), offsets, seed)
    return runs


def track_group(run, seed, tolerance=12.):
    """Сопоставить B2–B5 по непрерывности отстроек с пропуском ненайденных линий."""
    first, candidates, crossing = sweep_candidates(run)
    anchor = field_index(run, 4000)
    peaks = np.full((len(first), len(seed) + 1, 3), np.nan)
    peaks[:, 0] = first

    def follow(rows, guide):
        """Переносить опорные отстройки, обновляя их только измеренными совпадениями."""
        guide = guide.copy()
        missing = np.full((len(guide), len(guide)), tolerance**2)
        for i in rows:
            available = candidates[i]
            if not len(available):
                continue
            offsets = available[:, 0] - first[i, 0]
            distance = (guide[:, None] - offsets)**2
            labels, matches = linear_sum_assignment(np.column_stack((distance, missing)))
            for label, match in zip(labels, matches, strict=True):
                if match < len(available) and distance[label, match] < tolerance**2:
                    peaks[i, label + 1] = available[match]
                    guide[label] = offsets[match]
        return guide

    at_anchor = follow((anchor,), seed)
    follow(range(anchor + 1, len(first)), at_anchor)
    follow(range(anchor - 1, -1, -1), at_anchor)
    return peaks, crossing


def field_index(run, field):
    """Найти точный измеренный срез по метке поля."""
    return np.flatnonzero(run["field"] == field).item()


def temperature_label(run):
    """Подписать проход по показаниям термометра."""
    temperature = np.median(run["temperature"])
    return f"{1000 * temperature:.1f} мК" if temperature < .1 else f"{temperature:.2g} К"


def aligned_map(run, coordinate, relative):
    """Перенести спектры на общую ось, по желанию совместив первые линии."""
    anchor = run["peaks"][:, 0, 0] if relative else np.zeros(len(run["field"]))
    values = np.full((len(anchor), len(coordinate)), np.nan)
    for i in np.flatnonzero(np.isfinite(anchor)):
        values[i] = np.interp(coordinate + anchor[i], run["frequency"][i],
                              run["normalized"][i], left=np.nan, right=np.nan)
        if relative:
            # Снять общий уровень каждого среза, сохраняя глубину провалов.
            flank = (coordinate < -18) | (coordinate > 220)
            finite = values[i, flank][np.isfinite(values[i, flank])]
            if finite.size:
                values[i] -= np.median(finite)
    return values


def plot_survey_maps(runs, relative=False):
    """Показать обзор по абсолютной частоте или окрестность движущихся пиков."""
    coordinate = np.arange(-35., 251., 1.) if relative else np.arange(400., 6001., 6.)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharex=True, sharey=True, layout="constrained")
    for run, ax in zip(runs, axes.flat, strict=True):
        keep = (run["field"] >= 3000) & (run["field"] <= 5000)
        values = aligned_map(run, coordinate, relative)[keep]
        f1 = run["peaks"][keep, 0, 0]
        field = run["field"][keep]
        cap = max(.08, np.nanpercentile(-values, 98))
        mesh = ax.pcolormesh(coordinate, field, -values, shading="auto", cmap="magma",
                             vmin=0, vmax=cap)
        if relative:
            offsets = run["peaks"][keep, 1:, 0] - f1[:, None]
            h = np.broadcast_to(field[:, None], offsets.shape)
            ax.scatter(offsets, h, marker=".", s=4, color="#85e0f6", alpha=.55)
            for i in np.flatnonzero(run["crossing"][keep]):
                step = np.median(np.diff(field))
                ax.axhspan(field[i] - step / 2, field[i] + step / 2, color="0.8", alpha=.27)
        else:
            ax.plot(f1, field, color="#85e0f6", lw=.9, alpha=.8)
        ax.set_title(temperature_label(run))
        fig.colorbar(mesh, ax=ax, shrink=.79)
    fig.supxlabel(r"$f-f_{B_1}$, МГц" if relative else "Частота, МГц")
    fig.supylabel("Метка поля, Э")
    return fig


def centered_trace(run, field, coordinate):
    """Получить один спектр относительно B1 с вычтенным уровнем дальнего фона."""
    i = field_index(run, field)
    f1 = run["peaks"][i, 0, 0]
    if not np.isfinite(f1):
        return np.full_like(coordinate, np.nan)
    spectrum = np.interp(coordinate + f1, run["frequency"][i], run["normalized"][i],
                         left=np.nan, right=np.nan)
    flank = spectrum[(coordinate < -16) | (coordinate > 215)]
    return spectrum - np.nanmedian(flank) if np.isfinite(flank).any() else spectrum


def plot_field_cuts(runs, fields):
    """Сравнить форму пиков на одних полях при нескольких температурах."""
    coordinate = np.arange(-28., 236., .5)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
    for field, ax in zip(fields, axes.flat, strict=True):
        for run in runs:
            trace = centered_trace(run, field, coordinate)
            ax.plot(coordinate, trace, lw=1, label=temperature_label(run))
        ax.axvline(0, color="0.55", ls=":", lw=.8)
        ax.grid(alpha=.2)
        ax.set_title(f"{field:g} Э")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.supxlabel(r"Отстройка $f-f_{B_1}$, МГц")
    fig.supylabel("Нормированный модуль передачи, дБ")
    return fig


def plot_temperature_cuts(runs, fields):
    """Показать спектры при нагреве на нескольких фиксированных полях."""
    coordinate = np.arange(-28., 236., .5)
    columns = min(3, len(fields))
    rows = (len(fields) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12, 4.1 * rows), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for field, ax in zip(fields, axes.flat):
        for i, run in enumerate(runs):
            trace = centered_trace(run, field, coordinate)
            ax.plot(coordinate, trace + .50 * i, color=plt.cm.viridis(i / (len(runs) - 1)), lw=1)
        ax.set_title(f"{field:g} Э")
        ax.axvline(0, color="0.55", ls=":", lw=.8)
        ax.grid(axis="x", alpha=.2)
    for ax in axes.flat[len(fields):]:
        ax.set_visible(False)
    axes[0, 0].set_yticks(.50 * np.arange(len(runs)), [temperature_label(run) for run in runs])
    fig.supxlabel(r"$f-f_{B_1}$, МГц")
    return fig


def nearby_minima(runs, offset_limit=240., prominence=.04):
    """Собрать все локальные провалы рядом с B1, включая слабые и фоновые кандидаты."""
    records = []
    for name, run in runs.items():
        for i in np.flatnonzero(np.isfinite(run["peaks"][:, 0, 0])):
            f1 = run["peaks"][i, 0, 0]
            axis = run["frequency"][i]
            keep = (axis >= f1 - 12) & (axis <= f1 + offset_limit)
            freq, trace = axis[keep], run["normalized"][i, keep]
            if freq.size < 8:
                continue
            candidates = dips(freq, trace, prominence, 4., 1.)
            for f, strength, width in candidates:
                records.append((name, run["temperature"][i], run["field"][i], f1, f, strength, width,
                                run["crossing"][i]))
    return np.array(records, dtype=[("run", "U40"), ("T", float), ("H", float), ("B1", float),
                                    ("f", float), ("prominence", float), ("width", float), ("background", bool)])


def geometric_margins(solver, records, scales):
    """Вернуть зазоры до центральной отсечки и поля края при якоре B1=(0,0)."""
    first, inverse = np.unique(records["B1"], return_inverse=True)
    centers = fmr_center_frequency(solver, first[:, None], np.asarray(scales))
    center = centers[inverse]
    f = records["f"][:, None]
    return np.sqrt(center * (center + scales)) - f, center + scales * solver.edge - f


def phase_table(d_um=12.9):
    """Построить нормированные центральные и кольцевые корни без матричной модели."""
    disk = YukawaDisk(radius=.1, thickness=d_um * 1e-4, gamma_over_2pi=1.,
                      four_pi_M_s=REFERENCE_SCALE, H_a=0)
    disk.H_a = REFERENCE_SCALE * disk.solver.I0
    fields = np.geomspace(65., 2400., 105)

    def spectrum(values):
        return np.column_stack([phase_spectrum(disk, values, m, n_modes=count)
                                for m, count in ((0, 5), (1, 3), (2, 3))])

    labels = tuple((m, n) for m, count in ((0, 5), (1, 3), (2, 3)) for n in range(count))
    curves = DispersionTable(fields, spectrum(fields), labels)
    probe = np.linspace(95, 2200, 12) + .1
    np.testing.assert_allclose(curves.to_frequency(probe), spectrum(probe), atol=.012, rtol=0)
    return disk, curves


def fit_anchor(curves, observations, columns, modes):
    """Выбрать один f_M по указанным пикам обучения, без перестановки мод."""
    indices = curves.indices(modes)
    target = observations[:, columns] - observations[:, :1]

    def loss(scale):
        predicted = curves.off(observations[:, 0], scale)[:, indices]
        if not np.isfinite(predicted).all():
            return np.inf
        return float(np.mean((predicted - target)**2))

    grid = np.linspace(2500., 12500., 61)
    best = int(np.argmin([loss(scale) for scale in grid]))
    limits = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    answer = minimize_scalar(loss, bounds=limits, method="bounded")
    if not answer.success or not np.isfinite(answer.fun):
        raise ValueError(f"Не найден допустимый масштаб для {modes}.")
    return float(answer.x)


def mode_turns(disk, curves, first, scale, mode):
    """Вернуть положение поворотов и отношение внешнего масштаба к зазору от края."""
    center = curves.internal_from_first(first, scale) * REFERENCE_SCALE / scale
    frequency = curves.to_frequency(center)[curves.indices((mode,))[0]]
    left, right = turning_intervals(disk, frequency, center, mode[0])[0]
    if mode[0]:
        ell = turning_lengths(disk, frequency, center, mode[0], (left, right))[-1]
    else:
        slope = 2 * right * REFERENCE_SCALE * disk.solver.rise_derivative(right**2)
        ell = np.sqrt(disk.S * REFERENCE_SCALE / (4 * slope))
    return left / disk.R, right / disk.R, ell / (disk.R - right)


def repeatable_transition(fields, first, repeat):
    """Проверить скачок или плавную ступень по другому холодному проходу."""
    fields = np.asarray(fields)
    linear = np.column_stack((np.ones(fields.size), (fields - 4000) / 1000))
    quadratic = np.column_stack((linear, linear[:, 1]**2))

    def error(design, train, test):
        coefficients = np.linalg.lstsq(design, train, rcond=None)[0]
        return np.sqrt(np.mean((design @ coefficients - test)**2))

    options = []
    for center in (fields[2:-3] + fields[3:-2]) / 2:
        for width in (0., 75., 200.):
            step = (fields > center).astype(float) if width == 0 else .5 * (1 + np.tanh((fields - center) / width))
            options.append((center, width, np.column_stack((linear, step))))
    rows = []
    for train, test in ((first, repeat), (repeat, first)):
        selected = min(options, key=lambda option: error(option[2], train, train))
        step_size = np.linalg.lstsq(selected[2], train, rcond=None)[0][-1]
        rows.append((selected[0], selected[1], step_size, error(linear, train, test),
                     error(quadratic, train, test), error(selected[2], train, test)))
    return rows


def plot_temperature_trends(runs, fields):
    """Сравнить отстройки и ширины амплитудных минимумов при нагреве."""
    runs = sorted(runs, key=lambda run: np.median(run["temperature"]))
    names = (r"$B_2$", r"$B_3$", r"$B_4$", r"$B_5$")
    fig, axes = plt.subplots(2, len(fields), figsize=(12, 6), sharex=True, sharey="row",
                             layout="constrained")
    for field, (positions, widths) in zip(fields, axes.T, strict=True):
        indices = [field_index(run, field) for run in runs]
        temperatures = np.array([run["temperature"][i] for run, i in zip(runs, indices, strict=True)])
        tracks = np.array([run["peaks"][i] for run, i in zip(runs, indices, strict=True)])
        positions.set_title(f"{field:g} Э")
        offsets = tracks[:, 1:, 0] - tracks[:, :1, 0]
        for j, name in enumerate(names):
            p, = positions.plot(temperatures, offsets[:, j], "o-", ms=2.7, lw=.9, label=name)
            widths.plot(temperatures, tracks[:, j + 1, 2], "o-", ms=2.7, lw=.9, color=p.get_color())
        widths.set_xlabel("Температура, К")
    axes[0, 0].set_ylabel(r"$f-f_{B_1}$, МГц")
    axes[1, 0].set_ylabel("Ширина провала, МГц")
    axes[0, -1].legend(ncols=2, fontsize=8)
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.grid(alpha=.22)
    return fig


def plot_doublet(run, fields, doublet, suffix="first"):
    """Показать форму B2 и центры двух компонент одного холодного прохода."""
    fig, axes = plt.subplots(1, len(fields), figsize=(11, 3.4), sharey=True, layout="constrained")
    coordinate = np.arange(20., 73., .2)
    for ax, field in zip(axes, fields, strict=True):
        row = np.flatnonzero(doublet["H_label"] == field).item()
        f1 = run["peaks"][field_index(run, field), 0, 0]
        ax.plot(coordinate, centered_trace(run, field, coordinate), color="tab:blue")
        for name in ("pole_low", "pole_high"):
            offset = doublet[f"{name}_{suffix}"][row] - f1
            ax.axvline(offset, color="0.35", ls="--", lw=.85, alpha=.7)
        ax.set(title=f"{field:g} Э", xlabel=r"$f-f_{B_1}$, МГц")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Модуль передачи, дБ")
    fig.suptitle(temperature_label(run))
    return fig


def plot_neighbor_zooms(cases):
    """Показать близкие амплитудные минимумы за пределами группы B2."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), layout="constrained")
    for ax, (run, field, group) in zip(axes.flat, cases, strict=True):
        i = field_index(run, field)
        first, center = run["peaks"][i, [0, group - 1], 0]
        coordinate = run["frequency"][i] - first
        nearby = abs(coordinate - (center - first)) <= 14
        x, y = coordinate[nearby], run["normalized"][i, nearby]
        minima = dips(x, y, .015, 2., .65)
        selected = minima[np.argsort(minima[:, 1])[-2:]]
        ax.plot(x, y, color="tab:blue", lw=1.05)
        ax.scatter(selected[:, 0], np.interp(selected[:, 0], x, y), color="tab:orange", zorder=3)
        ax.set_title(fr"$B_{group}$, {field:g} Э, {temperature_label(run)}")
        ax.grid(alpha=.22)
    fig.supxlabel(r"$f-f_{B_1}$, МГц")
    fig.supylabel("Нормированный модуль передачи, дБ")
    return fig


def plot_doublet_fits(records):
    """Сравнить локальные измерения и модели с одним или двумя резонансами."""
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.2), layout="constrained")
    for ax, record in zip(axes.flat, records, strict=True):
        check = record.check
        center = check.one.center
        keep = abs(check.frequency - center) <= check.one.halfwindow
        x = check.frequency[keep]
        curve = np.linspace(x[0], x[-1], 350)
        amplitude = 20 * np.log10(abs(check.response[keep]))
        ax.plot(x - center, amplitude, ".", ms=2.8, color="tab:blue", label="Измерение")
        ax.plot(curve - center, 20 * np.log10(abs(check.one.predict(curve))), "--",
                color="0.35", lw=1.15, label="Одна линия")
        if check.frequencies is not None:
            ax.plot(curve - center, 20 * np.log10(abs(check.two.predict(curve))),
                    color="tab:orange", lw=1.3, label="Две линии")
            for f in check.frequencies:
                ax.axvline(f - center, color="tab:orange", ls=":", lw=.95)
            gap = np.diff(check.frequencies).item()
            status = f"Две линии, разность {gap:.1f} МГц"
        elif check.status == "single":
            status = "Одной линии достаточно"
        else:
            status = "Форма сложная, пара неустойчива"
        temperature = record.temperature
        label = f"{1000 * temperature:.1f} мК" if temperature < .1 else f"{temperature:.2g} К"
        ax.set_title(fr"$B_{record.group}$, {record.field:g} Э, {label}" + "\n" + status, fontsize=10)
        ax.grid(alpha=.22)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.supxlabel("Частота относительно главного минимума группы, МГц")
    fig.supylabel("Модуль локального отклика, дБ")
    return fig


def plot_doublet_coverage(records):
    """Показать, где группы проверены и как меняется расщепление поддержанных пар."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.2), sharey=True, layout="constrained")
    for group, ax in enumerate(axes, start=1):
        tested = [record for record in records if record.group == group]
        supported = [record for record in tested if record.supported]
        ax.scatter([record.field for record in tested], [record.temperature for record in tested],
                   color=".79", s=5)
        color = ax.scatter([record.field for record in supported],
                           [record.temperature for record in supported],
                           c=[np.diff(record.check.frequencies).item() for record in supported],
                           vmin=1.4, vmax=15, cmap="viridis", s=10)
        ax.set(title=fr"$B_{group}$", xticks=(3000, 4000, 5000), yscale="log",
               yticks=(.02, .1, .5, 2, 10))
        ax.set_yticklabels(("0,02", "0,1", "0,5", "2", "10"))
        ax.grid(alpha=.15)
    fig.supxlabel("Метка поля, Э")
    fig.supylabel("Измеренная температура, К")
    fig.colorbar(color, ax=axes, label="Расщепление, МГц", shrink=.85)
    return fig


# Столбцы наблюдений в setup_cold_tracks: B1, B2↓, B2↑, B3, B4, B5.
HYPOTHESES = {
    "Центральный ряд, нижняя B2": {1: (0, 1), 3: (0, 2), 4: (0, 3), 5: (0, 4)},
    "Центральный ряд, верхняя B2": {2: (0, 1), 3: (0, 2), 4: (0, 3), 5: (0, 4)},
    "Кольца m=±1 на B2 и B4": {1: (1, 0), 3: (0, 1), 4: (1, 1), 5: (0, 2)},
    "Кольца m=±2 на B2 и B4": {1: (2, 0), 3: (0, 1), 4: (2, 1), 5: (0, 2)},
    "Кольцо m=±1 на B3": {1: (0, 1), 3: (1, 1), 4: (0, 2), 5: (1, 2)},
    "Дублет (2,0)+(0,1)": {1: (2, 0), 2: (0, 1), 3: (0, 2), 4: (0, 3), 5: (0, 4)},
}


def held_out_hypotheses(curves, fields, first, repeat):
    """Проверить фиксированные назначения по другому блоку полей в другом проходе."""
    rows = []
    for lower in (True, False):
        train_mask = (fields <= 3850.) == lower
        train, test = first[train_mask], repeat[~train_mask]
        block = "низ → верх" if lower else "верх → низ"
        for name, assignments in HYPOTHESES.items():
            columns = tuple(assignments)
            modes = tuple(assignments.values())
            b2 = tuple(j for j in columns if j < 3)
            for anchor in (b2, (3,)):
                scale = fit_anchor(curves, train, anchor, tuple(assignments[j] for j in anchor))
                forecast = curves.off(test[:, 0], scale)[:, curves.indices(modes)]
                error = forecast - (test[:, columns] - test[:, :1])
                by_column = {j: k for k, j in enumerate(columns)}
                rmse_45 = np.sqrt(np.mean(error[:, [by_column[4], by_column[5]]]**2))
                other = (3,) if anchor == b2 else b2
                rmse_other = np.sqrt(np.mean(error[:, [by_column[j] for j in other]]**2))
                ordered = np.all(np.diff(forecast, axis=1) > 0) and np.all(forecast > 0)
                rows.append(dict(name=name, anchor="B2" if anchor == b2 else "B3", block=block,
                                 scale=scale, range=np.count_nonzero(~train_mask), rmse45=rmse_45,
                                 rmse_other=rmse_other, ordered=ordered))
    return rows
