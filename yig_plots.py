"""Графики для чтения расчёта Юкавы и сопоставления со спектрами."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Circle


def _diameter_axis(ax, R, r1=None):
    """Настроить ось вдоль диаметра и выделить разрешённый участок при заданном r₁."""
    ax.set(xlabel=r"Координата вдоль диаметра $x$", xlim=(-R, R))
    if r1 is None:
        ax.set_xticks([-R, -R/2, 0, R/2, R], [r"$-R$", r"$-R/2$", "0", r"$R/2$", r"$R$"])
    else:
        ax.axvspan(-r1, r1, color="tab:green", alpha=0.12)
        for boundary in (-r1, r1):
            ax.axvline(boundary, color="tab:green", ls=":", linewidth=1)
        ax.set_xticks([-R, -r1, 0, r1, R], [r"$-R$", r"$-r_1$", "0", r"$r_1$", r"$R$"])
    ax.grid(alpha=0.22)


def plot_demagnetization(disk):
    """Построить профили I(r) и H_d(r) вдоль диаметра диска."""
    x = np.linspace(-disk.R, disk.R, 2401)
    fig, (ax_I, ax_Hd) = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    ax_I.plot(x, disk.demag_factor(x))
    ax_I.set(ylabel=r"$I(r)$")
    ax_Hd.plot(x, disk.H_d(x))
    ax_Hd.set(ylabel=r"$H_d(r)$, Э")
    for ax in (ax_I, ax_Hd):
        _diameter_axis(ax, disk.R)
    return fig


def plot_central_zone(disk, H, frequency):
    """Показать границы дисперсии, уровень частоты и центральную разрешённую зону."""
    zone = disk.central_zone(frequency, H)
    r1 = None if zone is None else zone[1]
    x = np.linspace(-disk.R, disk.R, 2401)
    lower, upper = disk.dispersion_bounds(x, H)
    level = frequency / disk.gamma_over_2pi
    fig, ax = plt.subplots(figsize=(7.4, 3.7), layout="constrained")
    _diameter_axis(ax, disk.R, r1)
    ax.plot(x, lower, label=r"$H_i(r)$")
    ax.plot(x, upper, label=r"$\sqrt{B_i(r)H_i(r)}$")
    ax.axhline(level, color="0.3", ls="--", label=r"$\omega/\gamma$")
    if r1 is not None:
        ax.scatter([-r1, r1], [level, level], color="tab:green", zorder=3)
    title = fr"$H={H:g}$ Э, $f={frequency:g}$ МГц"
    ax.set(title=title if zone is not None else title + " · центральной зоны нет", ylabel="Э")
    ax.legend(loc="upper center", ncols=3)
    return fig


def plot_wavenumber(disk, H, frequency):
    """Построить k(r) внутри центральной зоны или вернуть None, если зоны нет."""
    zone = disk.central_zone(frequency, H)
    if zone is None:
        return None
    _, r1 = zone
    x = np.linspace(-r1, r1, 1001)
    fig, ax = plt.subplots(figsize=(7.4, 3.2), layout="constrained")
    _diameter_axis(ax, disk.R, r1)
    ax.plot(x, disk.k(x, frequency, H), color="tab:green")
    ax.set(ylabel=r"$k(r)$, см$^{-1}$")
    return fig


def plot_mode_profiles(disk, H, orders):
    """Схематические карты и диаметральные срезы осесимметричных мод."""
    fig, axes = plt.subplots(
        2, len(orders), squeeze=False, figsize=(4*len(orders), 7), layout="constrained",
        gridspec_kw={"height_ratios": [1, 0.65]},
    )
    xy = np.linspace(-1, 1, 501)
    xx, yy = np.meshgrid(xy, xy)
    radius_map = disk.R * np.hypot(xx, yy)
    norm = Normalize(-1, 1)
    for N, (ax_map, ax_cut) in zip(orders, axes.T):
        mode = disk.mode_profile(N, H)
        if mode is None:
            ax_map.set_title(f"N={N}: резонанс не найден")
            ax_map.set_axis_off()
            ax_cut.set_axis_off()
            continue
        frequency, radii, profile, nodes = mode
        r1 = radii[-1] / disk.R
        nodes = nodes / disk.R
        amplitude = np.ma.masked_where(radius_map > radii[-1], np.interp(radius_map, radii, profile))
        ax_map.add_patch(Circle((0, 0), 1, facecolor="0.92", edgecolor="0.4", zorder=0))
        ax_map.pcolormesh(xx, yy, amplitude, cmap="RdBu_r", norm=norm,
                          shading="auto", rasterized=True)
        for node in nodes:
            ax_map.add_patch(Circle((0, 0), node, fill=False, color="black", ls="--", lw=1))
        ax_map.add_patch(Circle((0, 0), r1, fill=False, color="forestgreen", ls=":", lw=1.8))
        ax_map.set(aspect="equal", xlim=(-1.03, 1.03), ylim=(-1.03, 1.03),
                   xlabel=r"$x/R$", ylabel=r"$y/R$",
                   title=f"N={N}; колец: {len(nodes)}\nf={frequency:.2f} МГц")

        cut = np.r_[-radii[:0:-1], radii] / disk.R
        ax_cut.axhline(0, color="0.5", lw=0.8)
        ax_cut.axvspan(-1, -r1, color="0.92")
        ax_cut.axvspan(r1, 1, color="0.92")
        ax_cut.plot(cut, np.r_[profile[:0:-1], profile], color="tab:blue")
        ax_cut.scatter(np.r_[-nodes, nodes], np.zeros(2*nodes.size), color="black", s=22, zorder=3)
        for boundary in (-r1, r1):
            ax_cut.axvline(boundary, color="forestgreen", ls=":")
        ax_cut.set(xlim=(-1.03, 1.03), ylim=(-0.6, 1.1), xlabel=r"$x/R$", ylabel=r"$A_{\mathrm{сх}}$",
                   title=f"Узлов на диаметре: {2*len(nodes)}\nОбластей одного знака: {2*len(nodes)+1}")
        ax_cut.grid(alpha=0.2)

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), ax=axes[0, :],
                 label="Схематическая амплитуда", shrink=0.8)
    fig.suptitle(fr"Осесимметричные моды $m=0$, $H={H:g}$ Э: схема")
    return fig


def _annotate_peaks(ax, peaks, *, count=None, show_frequency=False):
    """Подписать измеренные минимумы по порядку и при необходимости указать частоты."""
    for order, index in enumerate(peaks.indices[:count], start=1):
        frequency = peaks.frequency[index]
        label = f"p{order}\n{frequency:g}" if show_frequency else f"p{order}"
        ax.annotate(label, (frequency, peaks.trace_db[index]), xytext=(0, -12),
                    textcoords="offset points", ha="center", va="top", fontsize=9)


def _mark_predictions(ax, orders, frequencies, label):
    """Отметить расчётные частоты вертикальными линиями с номерами мод."""
    for column, (N, frequency) in enumerate(zip(orders, frequencies)):
        ax.axvline(frequency, color="forestgreen", ls="--", lw=1.2,
                   label=label if column == 0 else None)
        ax.text(frequency, 0.98 if column % 2 == 0 else 0.87, f"N={N}",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color="darkgreen")


def plot_experimental_peaks(data, peaks):
    """Показать минимумы на карте полей и на выбранном нормированном спектре."""
    fig, (ax_map, ax_trace) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    frequency, trace, indices = peaks.frequency, peaks.trace_db, peaks.indices
    nearby = np.abs(data.fields - peaks.field) <= 150
    selected = (frequency[0] <= data.frequency) & (data.frequency <= frequency[-1])
    normalized = data.normalized_db(nearby, peaks.reference_index)[:, selected]
    scale = max(0.05, float(np.percentile(np.abs(normalized), 99)))
    mesh = ax_map.pcolormesh(frequency, data.fields[nearby], normalized,
                             shading="auto", cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax_map.axhline(peaks.field, color="black", ls="--", lw=0.9)
    ax_map.scatter(frequency[indices], np.full(indices.size, peaks.field),
                   s=45, facecolors="none", edgecolors="black", zorder=3)
    ax_map.set(xlabel="Частота, МГц", ylabel="Поле H, Э", title="Провалы на карте измерений")
    fig.colorbar(mesh, ax=ax_map, label=r"$20\log_{10}|S_{21}/S_{21,\mathrm{ref}}|$, дБ")

    ax_trace.axhline(0, color="0.6", lw=0.8)
    ax_trace.plot(frequency, trace, color="tab:blue", lw=1, label="Измеренный спектр")
    ax_trace.scatter(frequency[indices], trace[indices], color="tab:red", s=30,
                     zorder=3, label="Найденные минимумы")
    ax_trace.vlines(frequency[indices], trace[indices], trace[indices] + peaks.prominences_db,
                    colors="tab:red", linestyles="--", alpha=0.7, label="Prominence")
    _annotate_peaks(ax_trace, peaks, show_frequency=True)
    ax_trace.set(xlabel="Частота, МГц", ylabel="Нормированная передача, дБ",
                 xlim=(frequency[0], frequency[-1]), title=f"Спектр при H={peaks.field:g} Э")
    ax_trace.margins(y=0.2)
    ax_trace.grid(alpha=0.2)
    ax_trace.legend(loc="lower right", fontsize=9)
    return fig


def plot_frequency_comparison(data, peaks, orders, frequencies, search_window):
    """Показать измеренные минимумы и расчётные частоты на общей шкале."""
    valid = [(N, f) for N, f in zip(orders, frequencies) if f is not None and np.isfinite(f)]
    positions = np.r_[peaks.frequency[[0, -1]], [f for _, f in valid]]
    low, high = positions.min() - 80, positions.max() + 80
    shown = (data.frequency >= low) & (data.frequency <= high)
    trace = data.normalized_db(peaks.field_index, peaks.reference_index)

    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    ax.plot(data.frequency[shown], trace[shown], lw=0.9, color="tab:blue",
            label="Измеренный нормированный спектр")
    ax.axvspan(*search_window, color="tab:red", alpha=0.07, label="Окно поиска минимумов")
    ax.scatter(peaks.frequencies, peaks.trace_db[peaks.indices], s=30, color="tab:red", zorder=3,
               label="Экспериментальные минимумы")
    _annotate_peaks(ax, peaks)
    if valid:
        valid_orders, valid_frequencies = zip(*valid)
        _mark_predictions(ax, valid_orders, valid_frequencies, "Предсказанные частоты (m=0)")
    ax.set(xlim=(low, high), xlabel="Частота, МГц", ylabel="Нормированная передача, дБ",
           title=f"Эксперимент и предсказания при H={peaks.field:g} Э")
    ax.margins(y=0.2)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=9)
    return fig


def plot_calibrated_spectrum(peaks, orders, frequencies, residuals, train_end):
    """Показать прогноз, ширины измеренных минимумов и ошибки частот на выбранном поле."""
    count = len(orders)
    indices = peaks.indices[:count]
    f, y = peaks.frequency, peaks.trace_db
    fig, (ax_spectrum, ax_residual) = plt.subplots(
        1, 2, figsize=(12, 4.7), layout="constrained", gridspec_kw={"width_ratios": [2, 1]},
    )
    ax_spectrum.plot(f, y, lw=1, color="tab:blue", label="Измеренный спектр")
    ax_spectrum.scatter(f[indices], y[indices], color="tab:red", s=30, zorder=3, label="Минимумы")
    ax_spectrum.hlines(peaks.width_levels_db[:count], peaks.left_MHz[:count], peaks.right_MHz[:count],
                       color="tab:orange", lw=2, label="Ширина на половине prominence")
    _mark_predictions(ax_spectrum, orders, frequencies, "Прогноз частот")
    _annotate_peaks(ax_spectrum, peaks, count=count)
    ax_spectrum.set(xlim=(f[0], f[-1]), xlabel="Частота, МГц",
                    ylabel="Нормированная передача, дБ", title=f"H={peaks.field:g} Э")
    ax_spectrum.margins(y=0.2)
    ax_spectrum.legend(loc="lower right", fontsize=8)

    ax_residual.axhline(0, color="black", lw=0.8)
    ax_residual.plot(orders, residuals, "o-", color="forestgreen")
    ax_residual.set(xticks=orders, xlabel="N (гипотеза)",
                    ylabel="Прогноз − эксперимент, МГц", title="Ошибки положения пиков")
    for ax in (ax_spectrum, ax_residual):
        ax.grid(alpha=0.2)
    fig.suptitle(f"Обучение до {train_end:g} Э. Прогноз при {peaks.field:g} Э")
    return fig


def plot_fmr_relation(f_M, centers, field_labels):
    """Показать связь f_c(f_M) для нескольких полей и её отклонение от хорды."""
    fig, (relation, curvature) = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    f_M_GHz = f_M / 1000
    fraction = (f_M - f_M[0]) / (f_M[-1] - f_M[0])
    for field, curve in zip(field_labels, centers, strict=True):
        line, = relation.plot(f_M_GHz, curve, label=f"{field:g} Э")
        chord = curve[0] + (curve[-1] - curve[0]) * fraction
        curvature.plot(f_M_GHz, curve - chord, color=line.get_color())
    relation.set(ylabel=r"$f_c$, МГц", title="Пары параметров по первой линии")
    relation.legend(title="Метка поля", fontsize=8)
    curvature.axhline(0, color="0.5", lw=0.8, ls="--")
    curvature.set(ylabel=r"$f_c$ минус прямая, МГц", title="Отклонение от прямой через концы")
    for ax in (relation, curvature):
        ax.set_xlabel(r"$f_M$, ГГц")
        ax.grid(alpha=0.2)
    return fig
