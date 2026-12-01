"""Подбор эффективных параметров центральных мод Юкавы (см, Э, МГц)."""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import roots_legendre


class CalibratedYukawa:
    """Параметры частот: g=gamma/(2*pi), C=H_i(0)-H, M=4*pi*M_s."""

    def __init__(self, radius, thickness, points=1201, order=64):
        """Подготовить интерполяцию размагничивания и квадратуру для заданного диска."""
        if radius <= 0 or thickness <= 0:
            raise ValueError("Радиус и толщина должны быть положительными.")
        self.R, self.S = radius, thickness
        radii = radius * (1 - (1 - np.linspace(0, 1, points))**2)
        half_thickness = thickness / 2

        def demag(r):
            """Вычислить размагничивающий множитель I(r) в средней плоскости диска."""
            square = r*r + half_thickness**2

            def integrand(theta):
                """Вычислить угловую часть подынтегрального выражения для I(r)."""
                distance = np.sqrt((radius - r)**2
                                   + 4*radius*r*np.sin(theta/2)**2
                                   + half_thickness**2)
                numerator = np.sqrt(square) - (square - radius*r*np.cos(theta)) / distance
                return numerator / (r*r*np.sin(theta)**2 + half_thickness**2)

            integral, _ = quad(integrand, 0, np.pi, epsabs=1e-9, epsrel=1e-10)
            return thickness * integral / (2*np.pi)

        factors = np.array([demag(r) for r in radii])
        self.I0 = factors[0]
        delta = self.I0 - factors
        self.rise = PchipInterpolator(radii**2, delta, extrapolate=False)
        self.inverse = PchipInterpolator(delta, radii**2, extrapolate=False)
        self.rise_derivative = self.rise.derivative()
        self.edge = delta[-1]
        nodes, weights = roots_legendre(order)
        self.t, self.weights = (nodes + 1)/2, weights/2

    def radius(self, delta):
        """Обратить I(0)-I(r), уточнив интерполяцию двумя шагами Ньютона."""
        target = np.clip(delta, 0, self.edge)
        r_squared = self.inverse(target)
        for _ in range(2):
            correction = (self.rise(r_squared) - target) / self.rise_derivative(r_squared)
            r_squared = np.clip(r_squared - correction, 0, self.R**2)
        return np.sqrt(r_squared)

    def phase_index(self, x, h0, M):
        """Вычислить (2/pi)*integral_0^r1(k dr) для x в центральной полосе."""
        x, h0 = np.broadcast_arrays(x, h0)
        r1 = self.radius((x - h0) / M)
        cutoff = np.sqrt(h0 * (h0 + M))
        center_gap = (cutoff - x) * (cutoff + x)
        # Подстановка r = width*sinh(u) разрешает узкую область у центра возле отсечки.
        width = np.sqrt(center_gap / (M * self.rise_derivative(0) * (2*h0 + M)))
        u1 = np.arcsinh(r1 / width)
        u = u1[..., None] * self.t
        r = width[..., None] * np.sinh(u)
        dr_dt = (width * u1)[..., None] * np.cosh(u)
        delta_h = M * self.rise(r**2)
        hi = h0[..., None] + delta_h
        denominator = center_gap[..., None] + delta_h * (hi + h0[..., None] + M)
        numerator = (x[..., None] - hi) * (x[..., None] + hi)
        q = np.sqrt(np.maximum(numerator, 0) / denominator)
        return 4/(np.pi*self.S) * ((q * np.arctan(q) * dr_dt) @ self.weights)

    def frequencies(self, fields, orders, parameters):
        """Вернуть частоты (поля, N); NaN означает отсутствие разрешимого корня."""
        g, C, M = parameters
        fields = np.atleast_1d(np.asarray(fields, dtype=float))
        orders = np.atleast_1d(np.asarray(orders, dtype=float))
        if fields.ndim != 1 or not np.all(np.isfinite(fields)):
            raise ValueError("Поля должны быть конечными и заданы одномерным массивом.")
        if orders.ndim != 1 or not np.all(np.isfinite(orders) & (orders > 0)):
            raise ValueError("Фазовые индексы должны быть положительными и конечными.")
        h0 = fields[:, None] + C
        if not np.isfinite([g, C, M]).all() or g <= 0 or M <= 0 or np.any(h0 <= 0):
            raise ValueError("Требуются g>0, M>0 и положительное внутреннее поле.")
        edge = h0 + M*self.edge
        cutoff = np.sqrt(h0*(h0 + M))
        limit = np.minimum(edge, cutoff)
        lower = np.broadcast_to(h0, (fields.size, orders.size)).copy()
        upper = np.broadcast_to(np.nextafter(limit, h0), lower.shape).copy()
        edge_first = (edge < cutoff).ravel()
        exists = np.ones_like(lower, dtype=bool)
        if np.any(edge_first):
            exists[edge_first] = self.phase_index(edge[edge_first], h0[edge_first], M) > orders
        # Одинаковые уравнения решаются одновременно для всех H и N.
        for _ in range(52):
            middle = lower + (upper - lower) / 2
            below = self.phase_index(middle, h0, M) < orders
            lower = np.where(below, middle, lower)
            upper = np.where(below, upper, middle)
        frequencies = g * (lower + (upper - lower) / 2)
        x = frequencies / g
        inside = (x > h0) & (x < limit) & (frequencies > g*h0) & (frequencies < g*limit)
        phase = self.phase_index(np.where(inside, x, h0), h0, M)
        converged = np.isclose(phase, orders, atol=1e-7, rtol=1e-8)
        return np.where(exists & inside & converged, frequencies, np.nan)


def fit_yukawa(model, fields, observed, orders):
    """Подобрать параметры по матрице частот (поля, N) на обучении."""
    fields = np.atleast_1d(np.asarray(fields, dtype=float))
    orders = np.atleast_1d(np.asarray(orders, dtype=float))
    observed = np.asarray(observed, dtype=float)
    if fields.ndim != 1 or orders.ndim != 1 or observed.shape != (fields.size, orders.size):
        raise ValueError("Ожидается матрица частот размера (число полей, число фазовых индексов).")
    if not np.isfinite(fields).all() or not np.isfinite(observed).all():
        raise ValueError("Обучающие поля и частоты должны быть конечными.")
    if np.unique(fields).size < 2 or observed.size < 3:
        raise ValueError("Для трёх параметров нужны хотя бы два разных поля и три частоты.")
    min_C = max(-3300.0, np.nextafter(-fields.min(), np.inf))
    if min_C >= -1500:
        raise ValueError("Обучающие поля слишком малы для заданного диапазона C.")
    bounds = ([1.5, min_C, 200], [3.5, -1500, 4500])

    def residual(parameters):
        """Вернуть ошибки частот на обучающих полях со штрафом за пропущенные корни."""
        prediction = model.frequencies(fields, orders, parameters)
        return np.nan_to_num(prediction - observed, nan=1e5).ravel()

    candidates = []
    for start in ([2.4, -2700, 1800], [2.8, -2500, 2500]):
        fit = least_squares(
            residual, np.clip(start, *bounds), bounds=bounds,
            x_scale=[2.5, 2700, 2000], diff_step=1e-4, max_nfev=150,
        )
        if fit.success and np.all(np.isfinite(model.frequencies(fields, orders, fit.x))):
            candidates.append(fit)
    if not candidates:
        raise RuntimeError("Подгонка не сошлась к допустимым частотам.")
    return min(candidates, key=lambda result: result.cost)
