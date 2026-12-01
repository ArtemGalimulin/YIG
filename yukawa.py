"""Поля, дисперсия и центральные моды диска Юкавы в гауссовой СГС."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import j0, jn_zeros

from yig_calibration import CalibratedYukawa


class YukawaDisk:
    """Длины в см, поля в Э, частоты в МГц. Рассчитывает центральные моды m=0."""

    def __init__(self, *, radius, thickness, gamma_over_2pi, four_pi_M_s, H_a):
        """Задать геометрию и магнитные параметры диска и подготовить решатель."""
        if not np.isfinite([radius, thickness, gamma_over_2pi, four_pi_M_s, H_a]).all():
            raise ValueError("Параметры диска должны быть конечными.")
        if gamma_over_2pi <= 0 or four_pi_M_s <= 0:
            raise ValueError("Требуются положительные γ/(2π) и 4πM_s.")
        self.solver = CalibratedYukawa(radius, thickness)
        self.R = radius
        self.S = thickness
        self.gamma_over_2pi = gamma_over_2pi
        self.four_pi_M_s = four_pi_M_s
        self.H_a = H_a

    @property
    def parameters(self):
        """Эффективные параметры (g, C, M) для пакетного решения фазового условия."""
        return self.gamma_over_2pi, self.H_a + self.H_d(0), self.four_pi_M_s

    def anisotropy_field(self, parameters):
        """Восстановить H_a из параметров (g, C, M)."""
        _, C, M = parameters
        return C + M * self.solver.I0

    def demag_factor(self, r):
        """I(r) из формулы (4), на той же сетке, что при подгонке."""
        return self.solver.I0 - self.solver.rise(np.asarray(r)**2)

    def H_d(self, r):
        """Вернуть размагничивающее поле −4πM_s I(r) в Э."""
        return -self.four_pi_M_s * self.demag_factor(r)

    def H_i(self, r, H):
        """Вернуть внутреннее поле H + H_a + H_d(r) в Э."""
        return H + self.H_a + self.H_d(r)

    def dispersion_bounds(self, r, H):
        """Нижняя и верхняя границы для ω/γ в локальной дисперсии."""
        hi = self.H_i(r, H)
        upper = np.sqrt(np.where(hi >= 0, hi * (hi + self.four_pi_M_s), np.nan))
        return hi, upper

    def central_frequency_band(self, H):
        """Открытый интервал частот для зоны от 0 до r₁ < R."""
        h0, cutoff = self.dispersion_bounds(0, H)
        if not np.isfinite(h0) or h0 <= 0:
            return None
        return (self.gamma_over_2pi * h0,
                self.gamma_over_2pi * min(self.H_i(self.R, H), cutoff))

    def central_zone(self, f_MHz, H):
        """Вернуть (0, r₁) для заданных частоты и поля или None вне центральной полосы."""
        band = self.central_frequency_band(H)
        if band is None or not band[0] < f_MHz < band[1]:
            return None
        delta = (f_MHz - band[0]) / (self.gamma_over_2pi * self.four_pi_M_s)
        r1 = float(self.solver.radius(delta))
        return (0.0, r1) if 0 < r1 < self.R else None

    def k(self, r, f_MHz, H):
        """Модуль локального волнового числа, см⁻¹, NaN вне разрешённой области."""
        h0, cutoff = self.dispersion_bounds(0, H)
        delta_h = self.four_pi_M_s * self.solver.rise(np.asarray(r)**2)
        if not np.isfinite(h0) or h0 <= 0:
            return np.full_like(delta_h, np.nan, dtype=float)

        x = f_MHz / self.gamma_over_2pi
        hi = h0 + delta_h
        # Разложение относительно центра сохраняет точность у верхней отсечки.
        cutoff_gap = (self.gamma_over_2pi * cutoff - f_MHz) / self.gamma_over_2pi
        denominator = cutoff_gap * (cutoff + x) + delta_h * (hi + h0 + self.four_pi_M_s)
        gap = (f_MHz - self.gamma_over_2pi * h0) / self.gamma_over_2pi - delta_h
        # На повороте зануляем остаток в пределах машинной погрешности.
        tolerance = 16 * np.finfo(float).eps * max(abs(x), abs(h0))
        gap = np.where(np.abs(gap) <= tolerance, 0.0, gap)
        allowed = (gap >= 0) & (denominator > 0)
        q = np.sqrt(np.maximum(gap, 0) * (x + hi) / np.where(allowed, denominator, np.nan))
        return (2 / self.S) * q * np.arctan(q)

    def resonance_frequency(self, N, H, *, phi_r1=-np.pi / 2):
        """Найти частоту для N=2n+1; phi_r1 в радианах. Без корня вернуть None."""
        if (isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer))
                or N < 1 or N % 2 == 0):
            raise ValueError("N должен быть положительным нечётным целым числом.")
        if not np.isfinite(phi_r1):
            raise ValueError("Фаза поворота должна быть конечной.")
        phi_0 = -np.pi / 2
        phase_index = (np.pi * (N - 1) - phi_0 - phi_r1) / np.pi
        if phase_index <= 0 or self.central_frequency_band(H) is None:
            return None
        frequency = self.solver.frequencies([H], [phase_index], self.parameters)[0, 0]
        return float(frequency) if np.isfinite(frequency) else None

    def mode_profile(self, N, H):
        """Частота, радиальная сетка, профиль J₀(∫k dr) и радиусы его узлов."""
        frequency = self.resonance_frequency(N, H)
        if frequency is None:
            return None
        zone = self.central_zone(frequency, H)
        if zone is None:
            return None
        _, r1 = zone
        radii = np.linspace(0, r1, 6001)
        phase = cumulative_trapezoid(self.k(radii, frequency, H), radii, initial=0)
        zeros = jn_zeros(0, (N - 1) // 2) if N > 1 else np.empty(0)
        return frequency, radii, j0(phase), np.interp(zeros, phase, radii)
