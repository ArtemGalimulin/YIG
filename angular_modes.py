"""Фазовое квантование Юкавы для углового порядка m скалярной амплитуды."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre


_nodes, _weights = roots_legendre(64)
_theta = np.pi * (_nodes + 1) / 2
_radial_jacobian = np.pi * np.sin(_theta) * _weights / 2


def turning_intervals(disk, f, H, m, points=641):
    """Найти все разрешённые радиальные интервалы заданной угловой гармоники."""
    central = disk.central_zone(f, H)
    if central is None:
        return []
    if m == 0:
        return [central]
    _, r1 = central
    x = np.unique(np.r_[np.linspace(0, 1, points), np.geomspace(1e-8, 0.1, points//6)])
    radii = r1 * x
    levels = radii * disk.k(radii, f, H) - abs(m)
    levels[[0, -1]] = -abs(m)

    def boundary(r):
        """Вычислить разность rk−|m| с точным значением у r₁."""
        return -abs(m) if r == r1 else r * disk.k(r, f, H) - abs(m)

    crossings = np.flatnonzero((levels[1:] > 0) != (levels[:-1] > 0))
    roots = [brentq(boundary, radii[i], radii[i+1], xtol=1e-13) for i in crossings]
    return list(zip(roots[::2], roots[1::2], strict=True))


def radial_action(disk, f, H, m, interval):
    """Вычислить интеграл k_r по одному разрешённому радиальному интервалу."""
    left, right = interval
    half_width = (right - left) / 2
    radii = (left + right) / 2 - half_width * np.cos(_theta)
    kr_squared = disk.k(radii, f, H)**2 - (m/radii)**2
    return half_width * (_radial_jacobian @ np.sqrt(np.maximum(kr_squared, 0)))


def phase_spectrum(disk, fields, m, n_modes=3, points=641):
    """Найти частоты n=0,… для центра либо одного углового кольца; NaN при отсутствии корня."""
    fields = np.atleast_1d(fields)
    if m == 0:
        return disk.solver.frequencies(fields, np.arange(1, 2*n_modes, 2), disk.parameters)
    targets = np.pi * (np.arange(n_modes) + 0.5)
    frequencies = np.full((len(fields), n_modes), np.nan)
    for i, H in enumerate(fields):
        band = disk.central_frequency_band(H)
        if band is None:
            continue
        left, right = band
        right -= 1e-7 * (right - left)

        def action(f):
            """Вернуть действие одного кольца или ноль до его появления."""
            intervals = turning_intervals(disk, f, H, m, points=points)
            if len(intervals) > 1:
                raise ValueError(f"При H={H:g} Э есть несколько колец. Нужна проверка их связи.")
            return radial_action(disk, f, H, m, intervals[0]) if intervals else 0.

        maximum = action(right)
        for n, target in enumerate(targets):
            if target >= maximum:
                break
            left = brentq(lambda f: action(f) - target, left, right, xtol=1e-7)
            frequencies[i, n] = left
    return frequencies


def turning_lengths(disk, f, H, m, interval):
    """Оценить масштабы двух простых поворотов из производной k_r²."""
    edges = np.asarray(interval)
    r1 = disk.central_zone(f, H)[1]
    step = 1e-3 * np.minimum.reduce([edges, r1-edges, np.full(2, edges[1]-edges[0])])

    def kr_squared(r):
        """Вычислить k_r², включая ближайшую формально запрещённую сторону."""
        return disk.k(r, f, H)**2 - (m/r)**2

    slopes = (kr_squared(edges + step) - kr_squared(edges - step)) / (2 * step)
    return np.abs(slopes)**(-1/3)


def interleave_sectors(central, other):
    """Вставить первые две моды второго сектора между первыми тремя центральной серии."""
    return np.column_stack((central[:, 0], other[:, 0], central[:, 1], other[:, 1], central[:, 2]))
