from collections.abc import Sequence

import pandas as pd

import config
from evaluation import evaluate
from model import solve
from preprocess import ModelData
from run_log import write


RESULT_COLUMNS = [
    "city", "w1", "w2", "n_opened", "eta_cov",
    "eta_pt_relative", "eta_pt_absolute", "solve_time",
]


def run_grid(city: str, data: ModelData, grid: Sequence[tuple[float, float]], stage: str,) -> pd.DataFrame:
    records, total = [], len(grid)
    width = len(str(total))

    for index, (w1, w2) in enumerate(grid, 1):
        print(
            f"[{city}][{index:0{width}d}/{total}] w1={w1:.2f}, w2={w2:.2f}",
            end="", flush=True,
        )
        objective, opened, solve_time = solve(data, data.F, w1, w2)

        if objective is None:
            print(f"  -> NO SOLUTION ({solve_time:.1f}s)")
            write(
                config.RUN_LOG_PATH, city=city, stage=stage,
                w1=w1, w2=w2, solve_time=solve_time,
            )
            continue

        eta_cov, eta_pt_relative, eta_pt_absolute = evaluate(data, opened)
        row = {
            "city": city, "w1": w1, "w2": w2, "n_opened": len(opened),
            "eta_cov": eta_cov, "eta_pt_relative": eta_pt_relative,
            "eta_pt_absolute": eta_pt_absolute, "solve_time": solve_time,
        }
        records.append(row)
        write(
            config.RUN_LOG_PATH, stage=stage, objective=objective,
            opened_stations=";".join(opened), **row,
        )
        print(
            f"  -> |S*|={len(opened)} eta_cov={eta_cov:.3f} "
            f"eta_pt_absolute={eta_pt_absolute:.3f} "
            f"eta_pt_relative={eta_pt_relative:.3f} ({solve_time:.1f}s)"
        )

    return pd.DataFrame(records, columns=RESULT_COLUMNS)
