"""Дипольные моды нормально насыщенного диска, усреднённые по толщине (СГС)."""

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.special import jnp_zeros, jv, jvp, roots_legendre


def film_factor(kd):
    """Вернуть продольный дипольный множитель бесконечной плёнки."""
    kd = np.asarray(kd, dtype=float)
    ratio = np.divide(-np.expm1(-kd), kd, out=np.ones_like(kd), where=kd != 0)
    return 1 - ratio


class BesselBasis:
    """Радиальный базис на единичном диске с мерой x dx, x=r/R."""

    def __init__(self, order, count):
        """Построить ортонормированные функции с гладким поведением на оси."""
        self.order = order
        roots = jnp_zeros(order, count if order else count - 1)
        self.roots = roots if order else np.r_[0., roots]
        values = jv(order, self.roots)
        norm = 0.5 * values**2
        if order:
            norm *= 1 - (order / self.roots)**2
        self.normalization = np.sqrt(norm)

    def evaluate(self, x):
        """Вычислить нормированные функции в точках x."""
        return jv(self.order, np.outer(x, self.roots)) / self.normalization

    def hankel(self, s):
        """Получить преобразование Ханкеля функций, продолженных нулём до бесконечности."""
        numerator = (s * jvp(self.order, s))[:, None] * jv(self.order, self.roots)
        denominator = self.roots**2 - s[:, None]**2
        coincident = np.isclose(s[:, None], self.roots, atol=1e-8, rtol=0)
        result = np.divide(numerator, denominator, where=~coincident,
                           out=np.zeros_like(numerator)) / self.normalization
        return np.where(coincident, self.normalization, result)


class DiskModes:
    """Проекция прецессии в секторе m цилиндрических компонент, где декартовы порядки m±1."""

    def __init__(self, disk, m=0, count=72, cutoff=None, step=0.8):
        """Собрать дипольную энергию и статическое размагничивание для заданного сектора."""
        if count < 2 or step <= 0 or (cutoff is not None and cutoff <= 0):
            raise ValueError("Нужны хотя бы две функции и положительные параметры квадратуры.")
        self.disk = disk
        self.m = m
        self.count = count
        self.orders = (abs(m - 1), abs(m + 1))
        self.bases = tuple(BesselBasis(order, count) for order in self.orders)
        self.cutoff = float(cutoff if cutoff is not None else 45 * count)
        self.dipolar = self._dipolar_matrix(step)
        nodes, weights = roots_legendre(6 * count)
        x = (nodes + 1) / 2
        field_weight = weights * x * disk.H_d(x * disk.R) / 2
        blocks = []
        for basis in self.bases:
            sample = basis.evaluate(x)
            blocks.append(sample.T @ (field_weight[:, None] * sample))
        self.energy = disk.four_pi_M_s * self.dipolar
        self.energy[:count, :count] += blocks[0]
        self.energy[count:, count:] += blocks[1]
        self.signs = np.repeat([1., -1.], count)

    def _dipolar_matrix(self, step):
        """Спроецировать продольный проектор Фурье на конечный диск."""
        intervals = int(np.ceil(self.cutoff / step))
        ds = self.cutoff / intervals
        s = ds * (np.arange(intervals) + 0.5)
        weight = np.sqrt(ds * s * film_factor(s * self.disk.S / self.disk.R) / 2)
        phase = (-1.)**((self.orders[1] - self.orders[0]) // 2)
        transforms = np.hstack([self.bases[0].hankel(s), phase * self.bases[1].hankel(s)])
        weighted = weight[:, None] * transforms
        return weighted.T @ weighted

    def at(self, H, modes=5, vectors=False):
        """Вернуть первые положительные частоты в МГц и при запросе собственные векторы."""
        if not 0 < modes <= self.count:
            raise ValueError("Число мод должно лежать между 1 и размером базиса.")
        if self.disk.H_i(0., H) <= 0:
            raise ValueError("Предполагается нормальное насыщение, H_i должно быть положительным.")
        energy = self.energy.copy()
        energy.flat[:: len(energy) + 1] += H + self.disk.H_a
        lower = cholesky(energy, lower=True)
        symmetric = lower.T @ (self.signs[:, None] * lower)
        selection = (self.count, self.count + modes - 1)
        if not vectors:
            values = eigh(symmetric, subset_by_index=selection, eigvals_only=True)
            return self.disk.gamma_over_2pi * values
        values, eigenvectors = eigh(symmetric, subset_by_index=selection)
        coefficients = solve_triangular(lower.T, eigenvectors)
        return self.disk.gamma_over_2pi * values, coefficients

    def spectrum(self, fields, modes=5):
        """Вычислить частоты по серии полей без сопоставления с экспериментом."""
        return np.array([self.at(field, modes) for field in fields])

    def profiles(self, x, coefficients):
        """Вернуть радиальные амплитуды m_r и m_phi при азимуте ноль."""
        minus = self.bases[0].evaluate(x) @ coefficients[:self.count]
        plus = self.bases[1].evaluate(x) @ coefficients[self.count:]
        return (minus + plus) / np.sqrt(2), 1j * (minus - plus) / np.sqrt(2)

    def uniform_overlap(self, coefficients):
        """Вычислить относительный вес связи с однородным круговым СВЧ-полем."""
        if self.m != 1:
            return np.zeros(coefficients.shape[1])
        norms = np.sum(coefficients**2, axis=0)
        return coefficients[0]**2 / norms
