import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT, OUTPUT_DIR = BASE_DIR / "data_original", BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CITIES = {
    "dc": {
        "name": "Washington, D.C.", "od": "dc_od_main_JT00_2023.csv",
        "xwalk": "dc_xwalk.csv", "bss": "202306-capitalbikeshare-tripdata.csv",
        "pt": [("rail", "wmata_rail"), ("bus", "wmata_bus")],
        "boundary": ("tl_2023_11_place", "1150000"),
    }
}

R_WALK_BSS, R_WALK_PT = 300, 30
R_RIDE_MIN, R_RIDE_DIR, R_RIDE_PT = 300, 5000, 2000
D_OD_MIN, T_PT_MAX_MIN, ALPHA = 1000, 20, 0.15

GUROBI_PARAMS = {
    "OutputFlag": 0, "MIPGap": 0.001, "Threads": os.cpu_count() or 1,
}

WEIGHT_VALUES = [i / 10 for i in range(10, 29, 2)]
EQUAL_WEIGHT_GRID = [(w, w) for w in WEIGHT_VALUES]
JOINT_W1_VALUES = [1.0, 1.5, 2.0, 2.5]
JOINT_WEIGHT_GRID = [(w1, w2) for w1 in JOINT_W1_VALUES for w2 in WEIGHT_VALUES if w2 > w1]


EQUAL_WEIGHT_RESULTS_PATH = OUTPUT_DIR / "equal_weight_results.csv"
JOINT_WEIGHT_RESULTS_PATH = OUTPUT_DIR / "joint_weight_results.csv"
RUN_LOG_PATH = OUTPUT_DIR / "run_log.csv"

CITY = CITY_NAME = DATA_DIR = OD_PATH = XWALK_PATH = BSS_PATH = PT_FEEDS = None


def set_city(city: str) -> None:
    global CITY, CITY_NAME, DATA_DIR, OD_PATH, XWALK_PATH, BSS_PATH, PT_FEEDS

    cfg = CITIES[city]
    CITY, CITY_NAME, DATA_DIR = city, cfg["name"], DATA_ROOT / city
    OD_PATH, XWALK_PATH, BSS_PATH = DATA_DIR / cfg["od"], DATA_DIR / cfg["xwalk"], DATA_DIR / cfg["bss"]
    PT_FEEDS = [
        (name, DATA_DIR / f"{prefix}_stops.txt", DATA_DIR / f"{prefix}_stop_times.txt")
        for name, prefix in cfg["pt"]
    ]
