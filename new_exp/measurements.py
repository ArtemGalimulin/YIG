"""Выделение наблюдаемых ветвей ЖИГ из исходных амплитуд и фаз S21."""

import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.stats import theilslopes

from new_exp.archive import extract_rar


FIELD_MIN, FIELD_MAX = 3500., 4150.
FROZEN_BACKGROUND = (3771., 3866.)
COLD_TRAIN = "s21(H)_0.02K.pickle"
COLD_TEST = "s21(H)_0.03K.pickle"
OLD = "FMR_YIG_students1.pickle"


class ArrayUnpickler(pickle.Unpickler):
    """Читать только измерительные структуры из массивов и скаляров NumPy."""

    def find_class(self, module, name):
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)
        raise pickle.UnpicklingError((module, name))


def read_pickle(path):
    """Загрузить исходный файл VNA."""
    with path.open("rb") as stream:
        return ArrayUnpickler(stream).load()


def dips(frequency, amplitude, prominence, distance, width):
    """Вернуть частоту минимума, выраженность и ширину на её половине."""
    step = np.median(np.diff(frequency))
    indices, props = find_peaks(-amplitude, prominence=prominence, distance=distance / step,
                               width=width / step)
    left, middle, right = amplitude[indices - 1], amplitude[indices], amplitude[indices + 1]
    center = frequency[indices] + .5 * step * (left - right) / (left - 2*middle + right)
    return np.column_stack((center, props["prominences"], props["widths"] * step))


def load_run(path):
    """Сохранить реальную частотную сетку, комплексный отклик и нормированный модуль."""
    raw = read_pickle(path)
    if "sdata" in raw:
        field = np.asarray(raw["feild"])
        frequency = np.asarray(raw["frequencies"]) / 1e6
        s21 = np.asarray(raw["sdata"])
        temperature = np.asarray(raw["T_real"])
        current = np.asarray(raw["I_magnet"])
        background = np.interp(frequency, np.asarray(raw["frequencies_ref"]) / 1e6, raw["S_ampl_dB_ref"])
        stamp = raw["date"]
    else:
        field = np.asarray(raw["field_array"])
        s21 = np.asarray(raw["S21_array"])
        vna = raw["VNA_parameters"]
        frequency = np.broadcast_to(np.linspace(*vna["freq_limits"], vna["nop"])/1e6, s21.shape)
        temperature = np.full(field.shape, .016)
        current = np.full(field.shape, np.nan)
        background = 20 * np.log10(abs(s21[np.flatnonzero(field == 0).item()]))
        stamp = ""
    if (frequency.shape != s21.shape or len(field) != len(s21)
            or not np.isfinite(s21).all() or np.any(s21 == 0)
            or not np.all(np.diff(frequency, axis=1) > 0) or not np.all(np.diff(field) > 0)):
        raise ValueError(f"Некорректная сетка или спектр {path.name}")
    return dict(name=path.name, stamp=stamp, field=field, current=current, temperature=temperature,
                frequency=frequency, s21=s21, normalized=20*np.log10(abs(s21)) - background)


def first_line(field, candidates):
    """Связать основную ветвь через независимую робастную оценку её наклона."""
    strongest = np.array([points[np.argmax(points[:, 1]), 0] if points.size else np.nan
                         for points in candidates])
    seed = (field >= 3350) & (field <= 4900) & np.isfinite(strongest)
    slope, _, _, _ = theilslopes(strongest[seed], field[seed])
    intercept = np.median(strongest[seed] - slope * (field[seed] - 4000))
    if not 1.8 < slope < 2.8:
        raise ValueError("Основная движущаяся ветвь не прослеживается")
    track = np.full((len(field), 3), np.nan)
    for row, points in enumerate(candidates):
        target = intercept + slope * (field[row] - 4000)
        close = points[abs(points[:, 0] - target) < (38 if field[row] >= 3350 else 85)]
        if len(close):
            track[row] = close[np.argmax(close[:, 1])]
    return track


def sweep_candidates(run):
    """Вернуть B1, все соседние минимумы каждого среза и маску неподвижного фона."""
    field, hertz, normalized = run["field"], run["frequency"], run["normalized"]
    candidates = [dips(f, trace, .055, 9., 1.) for f, trace in zip(hertz, normalized, strict=True)]
    first = first_line(field, candidates)
    crossing = np.zeros(len(field), dtype=bool)
    neighbors = [np.empty((0, 3)) for _ in field]
    for row, ((f1, _, _), freq, trace) in enumerate(zip(first, hertz, normalized, strict=True)):
        if not np.isfinite(f1):
            continue
        crossing[row] = any(f1 - 12 <= background <= f1 + 212 for background in FROZEN_BACKGROUND)
        if crossing[row]:
            continue
        fit = (freq >= f1 - 20) & (freq <= f1 + 200)
        peaks = dips(freq[fit], trace[fit], .03, 20., 2.)
        neighbors[row] = peaks[peaks[:, 0] > f1 + 17]
    return first, neighbors, crossing


def amplitude_branches(run):
    """Выделить первые пять минимумов в порядке частот для прежних проверок."""
    first, neighbors, crossing = sweep_candidates(run)
    modes = np.full((len(first), 5, 3), np.nan)
    modes[:, 0] = first
    for row, peaks in enumerate(neighbors):
        chosen = peaks[:4]
        modes[row, 1:len(chosen)+1] = chosen
    return modes, crossing


def fit_complex(frequency, s21, center, halfwindow):
    """Оценить центр и ширину комплексного полюса с линейным локальным фоном."""
    near = abs(frequency - center) <= 90
    f = frequency[near] - center
    trace = s21[near]
    if len(f) < 20:
        return np.full(3, np.nan)
    far = (abs(f[:-1]) > 18) & (abs(f[1:]) > 18)
    phase_slope = np.median(np.angle(trace[1:][far] * trace[:-1][far].conj()) / np.diff(f)[far])
    use = abs(f) <= halfwindow
    x = f[use]
    y = trace[use] * np.exp(-1j*phase_slope*x)
    if len(y) < 12:
        return np.full(3, np.nan)
    y = y / np.median(abs(y))
    backdrop = np.column_stack((np.ones(x.size), x / halfwindow))
    scale = np.linalg.norm(y - backdrop @ np.linalg.lstsq(backdrop, y, rcond=None)[0])
    if scale < 1e-12:
        return np.full(3, np.nan)

    def residual(parameters, sign):
        offset, width = parameters
        design = np.column_stack((backdrop, 1 / (x-offset + sign*1j*width)))
        error = design @ np.linalg.lstsq(design, y, rcond=None)[0] - y
        return np.r_[error.real, error.imag] / scale

    results = [least_squares(residual, (0., 3.), args=(sign,), bounds=([-5., .4], [5., 13.]),
                             max_nfev=40) for sign in (-1, 1)]
    result = min(results, key=lambda fit: fit.cost)
    if not result.success or result.active_mask.any():
        return np.full(3, np.nan)
    return np.array([center + result.x[0], 2*result.x[1], np.sqrt(2*result.cost)])


def analyze_run(run, complex_control):
    """Выдать численные центры и отметки устойчивости комплексного анализа."""
    modes, crossing = amplitude_branches(run)
    field = run["field"]
    complex_values = np.full((*modes.shape[:2], 2, 3), np.nan)
    if complex_control:
        for i in np.flatnonzero((field >= FIELD_MIN) & (field <= FIELD_MAX)):
            for j, (center, _, _) in enumerate(modes[i]):
                if np.isfinite(center):
                    for j_window, halfwindow in enumerate((8., 12.)):
                        complex_values[i, j, j_window] = fit_complex(run["frequency"][i], run["s21"][i],
                                                                   center, halfwindow)
    center, prominence, widths = modes.transpose(2, 0, 1)
    stable = np.isfinite(complex_values).all(axis=(2, 3))
    stable &= abs(complex_values[:, :, 0, 0] - complex_values[:, :, 1, 0]) <= 1
    stable &= np.all(complex_values[:, :, :, 2] <= .35, axis=2)
    return {key: run[key] for key in ("name", "stamp", "field", "current", "temperature")} | dict(
        center=center, widths=widths, prominence=prominence, crossing=crossing,
        pole=complex_values[:, :, 1, 0], pole_width=complex_values[:, :, 1, 1], stable=stable,
        working=(field >= FIELD_MIN) & (field <= FIELD_MAX) & np.isfinite(center).all(axis=1))


def analyze_archive(source, temporary):
    """Прочитать все прогоны, выполняя комплексный контроль на холодных сериях."""
    if source.is_file():
        extract_rar(source, temporary)
        source = Path(temporary)
    paths = sorted(source.glob("s21(H)_*.pickle"))
    if not paths:
        raise ValueError("Каталог не содержит измерений")
    return {path.name: analyze_run(load_run(path), path.name in (COLD_TRAIN, COLD_TEST))
            for path in paths}
