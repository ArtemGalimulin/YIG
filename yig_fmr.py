"""Связь f_c=gH_i(0) и f_M=g·4πM_s по измеренной частоте первой моды Юкавы."""

import numpy as np


def _positive_pair(first, second):
    """Привести входы к общей форме и проверить частотные единицы на допустимость."""
    first, second = np.broadcast_arrays(np.asarray(first, dtype=float), np.asarray(second, dtype=float))
    if not np.all(np.isfinite(first) & np.isfinite(second) & (first > 0) & (second > 0)):
        raise ValueError("Частоты должны быть положительными и конечными.")
    return first, second


def _first_mode_root(phase_index, lower, upper):
    """Найти корень убывающего фазового индекса на допустимом интервале."""
    if np.any(lower >= upper) or not np.all((phase_index(lower) > 1) & (phase_index(upper) < 1)):
        raise ValueError("В зоне 0–r₁ для заданной пары нет корня N=1.")
    for _ in range(47):
        middle = lower + (upper - lower) / 2
        above = phase_index(middle) > 1
        lower = np.where(above, middle, lower)
        upper = np.where(above, upper, middle)
    return lower + (upper - lower) / 2


def fmr_center_frequency(solver, f_fmr, f_M):
    """Найти f_c по частоте первой моды и f_M в МГц для заданной геометрии."""
    f_fmr, f_M = _positive_pair(f_fmr, f_M)
    x = f_fmr / f_M
    cutoff = 2 * x**2 / (1 + np.hypot(1, 2 * x))
    lower = np.maximum(cutoff, x - solver.edge) + 64 * np.finfo(float).eps * x
    # Дисперсия сохраняется при делении всех частотных величин на f_M.
    return f_M * _first_mode_root(lambda h0: solver.phase_index(x, h0, 1.), lower, x)


def fmr_magnetization_frequency(solver, f_fmr, f_c):
    """Найти f_M по частоте первой моды и f_c в МГц для заданной геометрии."""
    f_fmr, f_c = _positive_pair(f_fmr, f_c)
    gap = f_fmr - f_c
    if np.any(gap <= 0):
        raise ValueError("Для центральной зоны требуется f_FMR > f_c.")

    cutoff = gap * (f_fmr + f_c) / f_c
    minimum = np.maximum(cutoff, gap / solver.edge)
    # Отступ в единицах f_M должен разрешить разность f_c(f_c+f_M)−f_FMR².
    lower = minimum + 64 * np.finfo(float).eps * np.maximum(minimum, f_fmr**2 / f_c)
    # При таком верхнем f_M оценка 4R·q(0)²/d ограничивает полный набег сверху числом π.
    upper = np.maximum(2 * lower, cutoff * (1 + 4 * solver.R / (np.pi * solver.S)))
    return _first_mode_root(
        lambda f_M: solver.phase_index(f_fmr / f_M, f_c / f_M, 1.), lower, upper,
    )


def central_frequencies_from_fmr(solver, f_fmr, f_M, orders):
    """По измеренной ФМР и общему f_M вычислить центральные корни N для каждого измерения."""
    f_c = fmr_center_frequency(solver, f_fmr, f_M)
    return solver.frequencies(f_c, orders, (1., 0., f_M))
