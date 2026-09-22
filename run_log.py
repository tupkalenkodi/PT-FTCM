import csv


FIELDS = [
    "city", "stage", "w1", "w2", "delta", "realization", "objective",
    "n_opened", "eta_cov", "eta_pt_relative", "eta_pt_absolute",
    "n_station_intersection", "station_retention", "solve_time", "opened_stations",
]


def init(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        csv.writer(file).writerow(FIELDS)


def write(path, **values) -> None:
    with path.open("a", newline="") as file:
        csv.writer(file).writerow([values.get(field, "") for field in FIELDS])
        