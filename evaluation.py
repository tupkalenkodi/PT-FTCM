import numpy as np

from preprocess import ModelData


def evaluate(data: ModelData, opened: list[str]) -> tuple[float, float, float]:
    opened = set(opened)
    start, end = data.trips["start_station_id"], data.trips["end_station_id"]
    selected = start.isin(opened) & end.isin(opened)
    eta_cov = float(selected.mean()) if len(selected) else 0.0

    if not selected.any():
        return eta_cov, 0.0, 0.0

    trips = data.trips[selected]
    near_pt = trips["start_station_id"].map(data.near_pt) | trips["end_station_id"].map(data.near_pt)
    eta_pt_relative = float(np.mean(near_pt))
    return eta_cov, eta_pt_relative, eta_cov * eta_pt_relative
