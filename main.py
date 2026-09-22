from time import perf_counter

import pandas as pd

import config
from run_log import init
from behavior import run_grid
from preprocess import build_model_data

CITIES = ["dc"]
RUN_EQUAL_WEIGHT_EXPERIMENT = True
RUN_JOINT_WEIGHT_EXPERIMENT = True


def _save(frames: list[pd.DataFrame], path) -> None:
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes:02d}m {seconds:04.1f}s" if hours else f"{minutes}m {seconds:04.1f}s"


def _stage(label, run, frames, path) -> None:
    start = perf_counter()
    print(f"\n--- {label} ---")
    frames.append(run())
    _save(frames, path)
    print(f"--- {label} finished in {_duration(perf_counter() - start)} ---")


def main() -> None:
    init(config.RUN_LOG_PATH)
    equal_results, joint_results = [], []

    for city in CITIES:
        city_start = perf_counter()
        config.set_city(city)
        print(f"\n=== {config.CITY_NAME} ===")
        data = build_model_data()

        if RUN_EQUAL_WEIGHT_EXPERIMENT:
            _stage(
                "Equal-weight experiment",
                lambda: run_grid(city, data, config.EQUAL_WEIGHT_GRID, "equal_weight"),
                equal_results, config.EQUAL_WEIGHT_RESULTS_PATH,
            )

        if RUN_JOINT_WEIGHT_EXPERIMENT:
            _stage(
                "Joint-weight experiment",
                lambda: run_grid(city, data, config.JOINT_WEIGHT_GRID, "joint_weight"),
                joint_results, config.JOINT_WEIGHT_RESULTS_PATH,
            )

        print(
            f"=== Evaluation for {config.CITY_NAME} finished in "
            f"{_duration(perf_counter() - city_start)} ==="
        )

    print("\nSaved results:")
    for frames, path in [
        (equal_results, config.EQUAL_WEIGHT_RESULTS_PATH),
        (joint_results, config.JOINT_WEIGHT_RESULTS_PATH),
    ]:
        if frames:
            print(f"  {path}")
    print(f"  {config.RUN_LOG_PATH}")


if __name__ == "__main__":
    main()
