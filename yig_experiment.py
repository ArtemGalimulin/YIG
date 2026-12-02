"""Загрузка S21, выделение минимумов и оценка ошибок на блоке полей."""

import pickle
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class SpectrumPeaks:
    field: float
    field_index: int
    reference_field: float
    reference_index: int
    frequency: np.ndarray
    trace_db: np.ndarray
    indices: np.ndarray
    prominences_db: np.ndarray
    widths_MHz: np.ndarray
    left_MHz: np.ndarray
    right_MHz: np.ndarray
    width_levels_db: np.ndarray
    noise_db: float
    threshold_db: float

    @property
    def frequencies(self):
        """Вернуть частоты найденных минимумов в МГц."""
        return self.frequency[self.indices]


@dataclass(frozen=True)
class PeakBlock:
    requested: np.ndarray
    fields: np.ndarray
    frequencies: np.ndarray
    spectra: list[SpectrumPeaks]
    skipped: list[float]

    def nearest_index(self, H):
        """Найти индекс ближайшего поля среди полей с полным набором минимумов."""
        if not self.requested[0] <= H <= self.requested[-1]:
            raise ValueError("Выберите поле проверочного блока.")
        return int(np.argmin(np.abs(self.fields - H)))

    def widths(self):
        """Собрать ширины отобранных минимумов на половине выраженности в МГц."""
        return np.array([spectrum.widths_MHz[:self.frequencies.shape[1]] for spectrum in self.spectra])

    def spacings(self):
        """Вычислить интервалы в МГц между соседними минимумами на каждом поле."""
        return np.diff(self.frequencies, axis=1)


@dataclass(frozen=True)
class FMRData:
    fields: np.ndarray
    frequency: np.ndarray
    s21_db: np.ndarray
    description: str

    @classmethod
    def from_pickle(cls, path):
        """Загрузить исходный файл измерений проекта и построить частотную сетку."""
        with open(path, "rb") as stream:
            experiment = pickle.load(stream)
        fields = np.asarray(experiment["field_array"], dtype=float)
        vna = experiment["VNA_parameters"]
        frequency = np.linspace(*vna["freq_limits"], vna["nop"]) / 1e6
        s21 = np.asarray(experiment["S21_array"])
        if (fields.ndim != 1 or not fields.size or frequency.size < 5
                or s21.shape != (fields.size, frequency.size)
                or not np.isfinite(fields).all() or not np.isfinite(frequency).all()
                or not np.isfinite(s21).all() or np.any(s21 == 0)
                or np.any(np.diff(fields) <= 0) or np.any(np.diff(frequency) <= 0)):
            raise ValueError("Некорректные массивы измерений.")
        return cls(fields, frequency, 20 * np.log10(np.abs(s21)), experiment["description"])

    def calibration_fields(self, train_bounds, test_bounds, reference_H):
        """Выбрать измеренные поля для двух непересекающихся блоков после опорного поля."""
        train = self.fields[(self.fields >= train_bounds[0]) & (self.fields <= train_bounds[1])]
        test = self.fields[(self.fields >= test_bounds[0]) & (self.fields <= test_bounds[1])]
        if not train.size or not test.size:
            raise ValueError("Оба блока должны содержать измеренные поля.")
        if not reference_H < train[0] <= train[-1] < test[0]:
            raise ValueError("Опорное поле должно предшествовать обоим блокам, а блоки не пересекаться.")
        return train, test

    def normalized_db(self, field_index, reference_index):
        """Вычесть опорный спектр из выбранных спектров в дБ."""
        return self.s21_db[field_index] - self.s21_db[reference_index]

    def find_peaks(self, H, *, f_limits_MHz=None, reference_H=5000.0,
                   prominence_db=None, min_distance_MHz=10.0, min_width_MHz=2.0):
        """Отобрать минимумы на измеренной сетке, нормируя спектр на опорный."""
        if not np.isfinite(H) or not self.fields[0] <= H <= self.fields[-1]:
            raise ValueError("H должен лежать в измеренном диапазоне полей.")
        if (not np.isfinite(min_distance_MHz) or min_distance_MHz <= 0
                or not np.isfinite(min_width_MHz) or min_width_MHz <= 0):
            raise ValueError("Расстояние и ширина должны быть положительными.")
        if prominence_db is not None and (not np.isfinite(prominence_db) or prominence_db <= 0):
            raise ValueError("prominence_db должен быть положительным.")

        field_index = int(np.argmin(np.abs(self.fields - H)))
        references = np.flatnonzero(np.isclose(self.fields, reference_H, rtol=0, atol=1e-9))
        if references.size != 1:
            raise ValueError("Опорное поле должно присутствовать в измерениях.")
        reference_index = int(references[0])
        if field_index == reference_index:
            raise ValueError("Для поиска минимумов выберите поле вне опорного спектра.")

        low, high = (self.frequency[0], self.frequency[-1]) if f_limits_MHz is None else f_limits_MHz
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("Частотные границы должны быть конечными и возрастающими.")
        selected = (self.frequency >= low) & (self.frequency <= high)
        if np.count_nonzero(selected) < 5:
            raise ValueError("В диапазоне поиска должно быть не менее пяти точек.")
        frequency = self.frequency[selected]
        trace = self.normalized_db(field_index, reference_index)[selected]
        df = frequency[1] - frequency[0]

        # У второй разности дисперсия независимого шума равна 6σ².
        second_difference = np.diff(trace, n=2)
        mad = np.median(np.abs(second_difference - np.median(second_difference)))
        noise_db = 1.4826 * mad / np.sqrt(6)
        threshold = max(0.03, 5 * noise_db) if prominence_db is None else prominence_db
        indices, properties = find_peaks(
            -trace, prominence=threshold,
            distance=max(1, int(np.ceil(min_distance_MHz / df))), width=min_width_MHz / df,
        )
        samples = np.arange(frequency.size)
        return SpectrumPeaks(
            field=float(self.fields[field_index]), field_index=field_index,
            reference_field=float(self.fields[reference_index]), reference_index=reference_index,
            frequency=frequency, trace_db=trace, indices=indices,
            prominences_db=properties["prominences"], widths_MHz=properties["widths"] * df,
            left_MHz=np.interp(properties["left_ips"], samples, frequency),
            right_MHz=np.interp(properties["right_ips"], samples, frequency),
            width_levels_db=-properties["width_heights"], noise_db=noise_db, threshold_db=threshold,
        )

    def collect_calibration_peaks(self, fields, count, reference_H):
        """Единое фиксированное правило извлечения частот на обоих блоках."""
        fields = np.asarray(fields, dtype=float)
        if fields.ndim != 1 or not fields.size or np.any(np.diff(fields) <= 0) or count < 1:
            raise ValueError("Укажите возрастающий список полей и положительное число минимумов.")
        used, observations, spectra, skipped = [], [], [], []
        for field in fields:
            seed = self.find_peaks(field, reference_H=reference_H, f_limits_MHz=(1000, 4500))
            f0 = seed.frequency[np.argmin(seed.trace_db)]
            peaks = self.find_peaks(
                field, reference_H=reference_H, f_limits_MHz=(f0 - 20, f0 + 200),
                prominence_db=0.03, min_distance_MHz=20,
            )
            if peaks.indices.size < count:
                skipped.append(float(field))
                continue
            used.append(peaks.field)
            observations.append(peaks.frequencies[:count])
            spectra.append(peaks)
        if not used:
            raise ValueError(f"На полях {fields[0]:g}–{fields[-1]:g} Э не найдено по {count} минимумов.")
        return PeakBlock(fields, np.asarray(used), np.asarray(observations), spectra, skipped)


@dataclass(frozen=True)
class FrequencyErrors:
    predicted: np.ndarray
    residuals: np.ndarray
    mae: float
    rmse: float


def score_predictions(block, predicted):
    """Оценить только поля с полным набором измеренных минимумов."""
    if np.shape(predicted) != (block.requested.size, block.frequencies.shape[1]):
        raise ValueError("Для каждого запрошенного поля и номера N требуется одна частота.")
    indices = np.searchsorted(block.requested, block.fields)
    if np.any(indices >= block.requested.size) or not np.array_equal(block.requested[indices], block.fields):
        raise ValueError("Измеренные поля должны совпадать с полями прогноза.")
    scored = np.asarray(predicted)[indices]
    if not np.isfinite(scored).all():
        raise ValueError("На одном из оцениваемых полей модель не дала частоту для заданного N.")
    residuals = scored - block.frequencies
    return FrequencyErrors(scored, residuals, np.mean(np.abs(residuals)), np.sqrt(np.mean(residuals**2)))


def branch_statistics(*blocks):
    """Медиана и диапазон соседних интервалов и ширин на половине prominence."""
    spacings = np.concatenate([block.spacings() for block in blocks])
    widths = np.concatenate([block.widths() for block in blocks])
    return [(np.median(array), array.min(), array.max()) for array in (spacings, widths)]


def mode_errors(prediction, observed):
    """Посчитать MAE, RMSE и число частот, соседних интервалов и отстроек."""
    pairs = ((prediction, observed), (np.diff(prediction), np.diff(observed)),
             (prediction[:, 1:] - prediction[:, :1], observed[:, 1:] - observed[:, :1]))
    result = []
    for calculated, measured in pairs:
        residual = calculated - measured
        finite = residual[np.isfinite(residual)]
        if finite.size:
            mae = float(np.mean(np.abs(finite)))
            rmse = float(np.sqrt(np.mean(finite**2)))
        else:
            mae = rmse = float('nan')
        result.append((mae, rmse, finite.size))
    return result
