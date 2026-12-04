"""Поиск двух близких резонансов по комплексному S21 внутри каждой группы."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from new_exp.measurements import COLD_TEST, COLD_TRAIN, dips


@dataclass(frozen=True)
class ResonanceFit:
    """Локальный фон, комплексные амплитуды, центры и полуширины линий."""

    center: float
    halfwindow: float
    poles: np.ndarray
    coefficients: np.ndarray
    sign: int
    interior: bool

    def basis(self, offset):
        """Построить линейный фон и отклики отдельных резонансов."""
        centers, widths = self.poles
        response = 1 / (offset[:, None] - centers + 1j * self.sign * widths)
        return np.column_stack((np.ones(len(offset)), offset / self.halfwindow, response))

    def predict(self, frequency):
        """Вычислить комплексный отклик с вычтенной кабельной фазой."""
        return self.basis(frequency - self.center) @ self.coefficients


@dataclass(frozen=True)
class DoubletCheck:
    """Исходные точки, результат сравнения и модели для иллюстрации."""

    frequency: np.ndarray
    response: np.ndarray
    one: ResonanceFit
    two: ResonanceFit
    gain: float
    relative_error: float
    frequencies: tuple | None

    @property
    def status(self):
        """Отличить разрешённый дублет, достаточную одиночную модель и сомнительный срез."""
        if self.frequencies is not None:
            return "doublet"
        return "single" if self.relative_error <= .20 else "uncertain"


@dataclass(frozen=True)
class SurveyCheck:
    """Результат одной группы со ссылкой на проход, поле и соседние проверки."""

    run: str
    field: float
    temperature: float
    group: int
    first_peak: float
    check: DoubletCheck
    supported: bool = False


def strongest_in_groups(frequency, amplitude, tracked):
    """Уточнить центры групп по самым выраженным минимумам вблизи меток ветвей."""
    centers = tracked.copy()
    peaks = dips(frequency, amplitude, .015, 1., .6)
    for j in np.flatnonzero(np.isfinite(tracked)):
        # Окна соседних групп не перекрываются.
        distances = abs(np.delete(tracked, j) - tracked[j])
        radius = min(9., .45 * np.min(distances[np.isfinite(distances)], initial=np.inf))
        local = peaks[abs(peaks[:, 0] - tracked[j]) <= radius]
        if len(local):
            centers[j] = local[local[:, 1].argmax(), 0]
    return centers, peaks


def _fit(frequency, trace, center, halfwindow, mask, starts, signs):
    """Подобрать центры и ширины, исключая линейные коэффициенты из оптимизации."""
    x, y = frequency[mask] - center, trace[mask]
    count = starts[0].shape[1]
    background = np.column_stack((np.ones(len(x)), x / halfwindow))
    center_limit = min(10., halfwindow - 2.)
    lower = np.array([[-center_limit] * count, [.6] * count])
    upper = np.array([[center_limit] * count, [12.] * count])
    q, _ = np.linalg.qr(background)
    target = y - q @ (q.T @ y)
    scale = max(np.linalg.norm(target), 1e-12)
    evaluated = {}

    def design(poles, sign):
        """Выдать столбцы фона и комплексных резонансов на точках обучения."""
        positions, widths = poles.reshape(2, count)
        return np.column_stack((background, 1 / (x[:, None] - positions + 1j * sign * widths)))

    def evaluate(poles, sign):
        """Вычислить невязку и её производную с учётом исключения линейных параметров."""
        key = (sign, *poles)
        if evaluated.get("key") != key:
            response = design(poles, sign)[:, 2:]
            response_derivative = np.column_stack((response**2, -1j * sign * response**2))
            derivative = response_derivative - q @ (q.T @ response_derivative)
            columns = response - q @ (q.T @ response)
            adjoint = columns.conj().T
            gram = adjoint @ columns
            largest = np.max(gram.diagonal().real)
            determinant = (gram[0, 0].real * gram[-1, -1].real - abs(gram[0, -1])**2)
            if count == 1:
                inverse = np.array([[1 / max(largest, 1e-12)]])
            elif determinant > 1e-12 * largest**2:
                inverse = np.array([[gram[1, 1], -gram[0, 1]],
                                    [-gram[1, 0], gram[0, 0]]]) / determinant
            else:
                inverse = np.linalg.pinv(gram, rcond=1e-12, hermitian=True)
            inverse_design = inverse @ adjoint
            coefficients = inverse_design @ target
            error = columns @ coefficients - target
            direct = derivative * np.tile(coefficients, 2)
            # Производная невязки включает изменение амплитуд при сдвиге полюсов.
            adjoint_error = np.zeros((count, 2 * count), dtype=complex)
            adjoint_error[np.tile(np.arange(count), 2), np.arange(2 * count)] = derivative.conj().T @ error
            jacobian = direct - columns @ (inverse_design @ direct + inverse @ adjoint_error)
            evaluated.update(key=key, residual=np.r_[error.real, error.imag] / scale,
                             jacobian=np.vstack((jacobian.real, jacobian.imag)) / scale)
        return evaluated["residual"], evaluated["jacobian"]

    fits = []
    for sign in signs:
        for start in starts:
            point = np.clip(start, lower + .06, upper - .06)
            fit = least_squares(lambda p: evaluate(p, sign)[0], point.ravel(),
                                jac=lambda p: evaluate(p, sign)[1],
                                bounds=(lower.ravel(), upper.ravel()), max_nfev=45)
            fits.append((fit, sign))
    best, sign = min(fits, key=lambda pair: pair[0].cost)
    poles = best.x.reshape(2, count)
    order = np.argsort(poles[0])
    poles = poles[:, order]
    coefficients = np.linalg.lstsq(design(poles, sign), y, rcond=None)[0]
    interior = best.success and np.all(poles > lower + .02) and np.all(poles < upper - .02)
    return ResonanceFit(center, halfwindow, poles, coefficients, sign, bool(interior))


def resolve_group(frequency, s21, center, halfwindows=(13., 17.), nearby=()):
    """Проверить выигрыш двух линий на независимой половине точек и в двух окнах."""
    wide = abs(frequency - center) <= 90.
    x, trace = frequency[wide], s21[wide]
    step = np.median(np.diff(x)) if len(x) > 1 else np.inf
    inner, outer = halfwindows
    if (inner < 9 or outer - inner < 2 or x.size < 20
            or min(center - x[0], x[-1] - center) < outer):
        return None
    flank = (abs(x[1:] - center) > 22) & (abs(x[:-1] - center) > 22)
    if not flank.any():
        return None
    slope = np.median(np.angle(trace[1:][flank] * trace[:-1][flank].conj()) / np.diff(x)[flank])
    use = abs(x - center) <= outer
    x, trace = x[use], trace[use] * np.exp(-1j * slope * (x[use] - center))
    trace = trace / np.median(abs(trace))
    min_gap = max(1.4, 2 * step)
    nearby = np.asarray(nearby)
    one_start = (np.array([[0.], [3.]]),)
    indices = np.arange(len(trace))

    def score(halfwindow, parity, seed=None):
        """Обучить на одной половине сетки и измерить ошибку на другой."""
        inside = abs(x - center) <= halfwindow
        test = inside & (indices % 2 == parity)
        train = inside & ~test
        if min(train.sum(), test.sum()) < 9:
            return None
        one = _fit(x, trace, center, halfwindow, train, one_start, (-1, 1))
        start = np.array([[-3., 3.], [2.4, 3.2]])
        starts = [start]
        if seed is not None:
            starts.insert(0, seed)
        else:
            if len(nearby) >= 2:
                starts.append(np.array([np.sort(nearby[:2] - center), [2.5, 2.5]]))
            else:
                starts.extend((np.array([[-5., 0.], [2.4, 3.2]]),
                               np.array([[0., 5.], [3.2, 2.4]])))
        two = _fit(x, trace, center, halfwindow, train, starts, (one.sign,))
        first_error = np.sqrt(np.mean(abs(one.predict(x[test]) - trace[test])**2))
        second_error = np.sqrt(np.mean(abs(two.predict(x[test]) - trace[test])**2))
        background = one.basis(x[test] - center)[:, :2]
        signal = trace[test] - background @ one.coefficients[:2]
        relative = first_error / max(np.sqrt(np.mean(abs(signal)**2)), 1e-12)
        height = abs(two.coefficients[2:]) / two.poles[1]
        gap = np.diff(two.poles[0]).item()
        good = (two.interior and min_gap <= gap <= 15.
                and height.min() >= max(.1 * height.max(), 3 * second_error))
        return one, two, 1 - second_error / max(first_error, 1e-12), relative, good

    first = score(inner, 0)
    if first is None:
        return None
    one, two, gain, relative, good = first
    gains = [gain]
    relatives = [relative]
    positions = [two.poles[0]]
    accepted = good and gain >= .20
    if accepted:
        for window, parity in ((inner, 1), (outer, 0), (outer, 1)):
            result = score(window, parity, two.poles)
            if result is None:
                accepted = False
                break
            _, trial, gain, relative, good = result
            gains.append(gain)
            relatives.append(relative)
            positions.append(trial.poles[0])
            if not good or gain < .20 or np.max(np.ptp(positions, axis=0)) > 1.:
                accepted = False
                break
    frequencies = tuple(center + np.median(positions, axis=0)) if accepted else None
    return DoubletCheck(x, trace, one, two, min(gains), max(relatives), frequencies)


def check_spectrum(run, row):
    """Разрешить дублеты во всех найденных группах одного чистого среза."""
    if run["crossing"][row]:
        return None
    frequency = run["frequency"][row]
    raw = run["s21"][row]
    centers, peaks = strongest_in_groups(frequency, run["normalized"][row], run["peaks"][row, :, 0])
    groups = []
    for j, center in enumerate(centers):
        if not np.isfinite(center):
            groups.append(None)
            continue
        distances = abs(np.delete(centers, j) - center)
        outer = min(17., .48 * np.min(distances[np.isfinite(distances)], initial=np.inf))
        inner = min(13., outer - 2.5)
        near = peaks[abs(peaks[:, 0] - center) <= min(9., inner - 1.)]
        ordered = near[np.argsort(-near[:, 1]), 0]
        groups.append(resolve_group(frequency, raw, center, (inner, outer), ordered))
    return groups


def _check_run(run):
    """Проверить все группы в доступных срезах от 3000 до 5000 Э."""
    records = []
    selected = (run["field"] >= 3000) & (run["field"] <= 5000) & ~run["crossing"]
    for row in np.flatnonzero(selected):
        for group, check in enumerate(check_spectrum(run, row), start=1):
            if check is not None:
                records.append((row, SurveyCheck(run["name"], run["field"][row],
                                run["temperature"][row], group, run["peaks"][row, 0, 0], check)))
    return records


def scan_doublets(runs, workers=1):
    """Проверить все проходы и отметить пары, продолжающиеся на соседних полях или в повторе."""
    if workers == 1:
        per_run = list(map(_check_run, runs.values()))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_run = list(pool.map(_check_run, runs.values()))
    records = [(row, record) for track in per_run for row, record in track]
    split = {(record.run, row, record.group): record for row, record in records
             if record.check.frequencies is not None}
    repeat = {COLD_TRAIN: COLD_TEST, COLD_TEST: COLD_TRAIN}
    cold = {(record.run, record.field, record.group): record for record in split.values()
            if record.run in repeat}
    results = []
    for row, record in records:
        connected = False
        if record.check.frequencies is not None:
            frequencies = np.asarray(record.check.frequencies)
            for other in (split.get((record.run, row - 1, record.group)),
                          split.get((record.run, row + 1, record.group))):
                if other is not None:
                    drift = other.first_peak - record.first_peak
                    connected |= bool(np.max(abs(np.asarray(other.check.frequencies) - frequencies - drift)) <= 4.)
            other = cold.get((repeat.get(record.run), record.field, record.group))
            if other is not None:
                connected |= bool(np.max(abs(np.asarray(other.check.frequencies) - frequencies)) <= 1.)
        results.append(replace(record, supported=connected))
    return results
