"""Чтение измеренных частот первой линии из температурных проходов."""

import numpy as np


def fmr_temperature_tracks(path, run_names):
    """Read B1 and measured temperature for selected passes on a common current grid."""
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    runs = [table[table["run"] == name] for name in run_names]
    currents = runs[0]["I_A"]
    if not currents.size:
        raise ValueError(f"No data for the reference run {run_names[0]}.")
    for run in runs:
        np.testing.assert_array_equal(run["I_A"], currents)
    return (currents, np.array([np.median(run["T_K"]) for run in runs]),
            np.array([run["B1_MHz"] for run in runs]))
