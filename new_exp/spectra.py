"""Спектры фазового интеграла и конечного диска в частотных единицах."""

from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares, minimize_scalar

from angular_modes import phase_spectrum, turning_intervals, turning_lengths
from new_exp.dipolar import DiskModes
from yukawa import YukawaDisk


REFERENCE_SCALE = 1000.
LITERATURE_SCALE = 2.802 * 2495.
RADIAL_MODES = tuple((m, n) for m, count in ((0, 5), (1, 3), (2, 3)) for n in range(count))
SERIES = {
    "odd": tuple((0, n) for n in range(5)),
    "mixed_1": ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)),
    "mixed_2": ((0, 0), (2, 0), (0, 1), (2, 1), (0, 2)),
    "all_N": ((0, 0), "N2", (0, 1), "N4", (0, 2)),
}
SCALE_GRID = np.linspace(1700., 12500., 109)
ANCHORS = {"all": (1, 2, 3, 4), "B1_B2": (1,), "B1_B5": (4,), "B1_B2_B5": (1, 4)}


class DispersionTable:
    """Обращение спектра по выбранной опорной частоте и прогноз по полю."""

    def __init__(self, internal, frequencies, labels):
        if not (np.isfinite(frequencies).all() and np.all(np.diff(frequencies, axis=0) > 0)):
            raise ValueError("Для обращения нужны конечные монотонные ветви")
        self.internal, self.frequencies, self.labels = internal, frequencies, tuple(labels)
        self.to_frequency = PchipInterpolator(internal, frequencies, extrapolate=False)
        self.inverse = tuple(PchipInterpolator(column, internal, extrapolate=False)
                             for column in frequencies.T)
        self.relative = tuple(PchipInterpolator(column, frequencies - column[:, None], extrapolate=False)
                              for column in frequencies.T)

    def indices(self, modes):
        """Перевести обозначения мод в номера столбцов."""
        return tuple(self.labels.index(mode) for mode in modes)

    def off(self, first, scale, anchor=0):
        """Вернуть отстройки спектра от якоря."""
        first = np.asarray(first)
        return self.relative[anchor](first * REFERENCE_SCALE / scale) * scale / REFERENCE_SCALE

    def internal_from_first(self, first, scale, anchor=0):
        """Восстановить частотный эквивалент центрального поля."""
        return self.inverse[anchor](first * REFERENCE_SCALE / scale) * scale / REFERENCE_SCALE

    def field_fit(self, field, first, scale, anchor=0):
        """Подобрать линейную зависимость внутреннего поля только по первой ветви."""
        return np.polyfit(field - 4000, self.internal_from_first(first, scale, anchor), 1)

    def field_forecast(self, field, coefficients, scale, indices):
        """Вычислить все частоты на заданных метках поля."""
        center = np.polyval(coefficients, field - 4000) * REFERENCE_SCALE / scale
        return self.to_frequency(center)[:, indices] * scale / REFERENCE_SCALE


class DiskSpectra:
    """Два расчёта при одинаковом d/R и одном магнитном масштабе."""

    def __init__(self, d_um, grid_points=115):
        self.d_um = d_um
        self.disk = YukawaDisk(radius=.1, thickness=d_um * 1e-4, gamma_over_2pi=1.,
                              four_pi_M_s=REFERENCE_SCALE, H_a=0)
        self.disk.H_a = REFERENCE_SCALE * self.disk.solver.I0
        self.internal = np.linspace(100., 3250., grid_points)
        self.phase = DispersionTable(self.internal, self.phases(self.internal), (*RADIAL_MODES, "N2", "N4"))
        probe = np.linspace(165, 3120, 12) + .1
        np.testing.assert_allclose(self.phase.to_frequency(probe), self.phases(probe), atol=.003, rtol=0)
        self.matrix_models = {m: DiskModes(self.disk, m=m+1, count=64) for m in (-2, -1, 0, 1, 2)}
        matrix_labels = (*RADIAL_MODES, *((m, n) for m in (-1, -2) for n in range(3)))
        self.matrix = DispersionTable(self.internal, self.matrix_frequencies(self.internal), matrix_labels)
        np.testing.assert_allclose(self.matrix.to_frequency(probe), self.matrix_frequencies(probe),
                                   atol=.003, rtol=0)
        phase_grid = np.arange(.15, 9.91, .15)
        central_grid = self.disk.solver.frequencies(self.internal, phase_grid, self.disk.parameters)
        self.phase_interpolator = CubicSpline(phase_grid, central_grid, axis=1)
        self._check_matrix()

    def phases(self, interior):
        """Считать нечётную серию, реальные кольца и формальные чётные N."""
        central = phase_spectrum(self.disk, interior, 0, n_modes=5)
        rings = [phase_spectrum(self.disk, interior, m, n_modes=3, points=641) for m in (1, 2)]
        even = self.disk.solver.frequencies(interior, [2, 4], self.disk.parameters)
        return np.column_stack((central, *rings, even))

    def matrix_frequencies(self, interior):
        """Вычислить спектр дипольной задачи на всём диске для пяти секторов."""
        frequencies = [self.matrix_models[m].spectrum(interior, modes=5 if m == 0 else 3)
                       for m in (0, 1, 2, -1, -2)]
        return np.column_stack(frequencies)

    def phase_defect(self, delta):
        """Сдвинуть полный фазовый индекс нечётной серии на δ."""
        orders = np.arange(1, 10, 2) + delta
        return DispersionTable(self.internal, self.phase_interpolator(orders), SERIES["odd"])

    def _check_matrix(self):
        """Проверить сходимость конечного базиса в трёх представительных полях."""
        probe = np.array([300., 675., 1250.])
        for m in (-2, -1, 0, 1, 2):
            high_resolution = DiskModes(self.disk, m=m+1, count=104)
            n = 5 if m == 0 else 3
            actual = self.matrix_models[m].spectrum(probe, modes=n)
            expected = high_resolution.spectrum(probe, modes=n)
            np.testing.assert_allclose(actual, expected, atol=.012, rtol=0)


def has_order(values):
    """Проверить, что ряд конечен и строго упорядочен по частоте на каждом поле."""
    return bool(np.isfinite(values).all() and np.all(np.diff(values, axis=-1) > 0))


def scale_from_offsets(curves, observations, indices, columns):
    """Настроить f_M по заданному подмножеству отстроек."""
    first = observations[:, 0]
    target = observations[:, columns] - first[:, None]

    def loss(scale):
        predicted = curves.off(first, scale, indices[0])[:, indices]
        if not has_order(predicted):
            return 1e12
        residual = predicted[:, columns] - target
        return float(np.mean(residual**2))

    costs = np.array([loss(value) for value in SCALE_GRID])
    best = int(np.argmin(costs))
    low, high = SCALE_GRID[max(best - 1, 0)], SCALE_GRID[min(best + 1, len(costs) - 1)]
    result = minimize_scalar(loss, method="bounded", bounds=(low, high), options={"xatol": .004})
    if result.fun >= 1e12:
        return np.nan, np.nan
    return float(result.x), float(np.sqrt(result.fun))


def calibrate_defect(disk, measured):
    """Оценить свободную фазовую добавку по двум отстройкам B2 и B5."""
    first = measured[:, 0]
    observed = measured[:, (1, 4)] - first[:, None]

    def residual(parameters):
        scale, delta = parameters
        curves = disk.phase_defect(delta)
        return np.nan_to_num(curves.off(first, scale)[:, (1, 4)] - observed, nan=1e5).ravel()

    nominal, _ = scale_from_offsets(disk.phase, measured, (0, 1, 2, 3, 4), (1, 4))
    fits = [least_squares(residual, (nominal, delta), bounds=([1700., -.75], [12500., .75]),
                          x_scale=(nominal, .4), max_nfev=100) for delta in (-.4, 0., .4)]
    fit = min(fits, key=lambda answer: answer.cost)
    if not fit.success:
        raise RuntimeError(fit.message)
    return (*map(float, fit.x), float(np.sqrt(np.mean(fit.fun**2))))


def choose_assignments(curves, measured, anchor, count=6):
    """Ранжировать различные ряды без повторного использования одной моды."""
    modes = [curves.labels.index(mode) for mode in RADIAL_MODES]
    anchor_index = curves.labels.index(anchor)
    choices = np.array(list((anchor_index, *rest) for rest in combinations(
        [i for i in modes if i != anchor_index], 4)))
    scores = np.full(len(choices), np.inf)
    at_best = choices.copy()
    observed = measured[:, 1:] - measured[:, :1]
    for scale in SCALE_GRID:
        pool = np.take(curves.off(measured[:, 0], scale, anchor_index), choices, axis=1)
        order = np.argsort(pool[0, :, 1:], axis=1) + 1
        order = np.column_stack((np.zeros(len(choices), dtype=int), order))
        ordered = np.take_along_axis(pool, order[None, :, :], axis=2)
        errors = np.mean((ordered[:, :, 1:] - observed[:, None, :])**2, axis=(0, 2))
        errors[~np.all(np.diff(ordered, axis=2) > 0, axis=(0, 2))] = np.inf
        better = errors < scores
        scores[better] = errors[better]
        at_best[better] = np.take_along_axis(choices[better], order[better], axis=1)
    answer = []
    for i in np.argsort(scores)[:16]:
        if np.isfinite(scores[i]):
            indices = tuple(at_best[i])
            scale, error = scale_from_offsets(curves, measured, indices, ANCHORS["all"])
            if np.isfinite(scale):
                answer.append((error, scale, indices))
    return sorted(answer)[:count]


def applicability(disk, first, scale, modes):
    """Оценить размеры зон поворота при масштабе, полученном на обучении."""
    center = disk.phase.internal_from_first(first, scale) * REFERENCE_SCALE / scale
    frequencies = disk.phase.to_frequency(center)
    rows = []
    for mode in modes:
        m, n = mode
        f = frequencies[disk.phase.labels.index(mode)]
        left, right = turning_intervals(disk.disk, f, center, m)[0]
        if m == 0:
            slope = 2 * right * REFERENCE_SCALE * disk.disk.solver.rise_derivative(right**2)
            ell = np.sqrt(disk.disk.S * REFERENCE_SCALE / (4 * slope))
            against_width = ell / right
        else:
            ell_minus, ell = turning_lengths(disk.disk, f, center, m, (left, right))
            against_width = (ell_minus + ell) / (right - left)
        rows.append(dict(m=m, n=n, r_minus=left/disk.disk.R, r_plus=right/disk.disk.R,
                         edge_ratio=ell/(disk.disk.R-right), zone_ratio=against_width))
    return rows
