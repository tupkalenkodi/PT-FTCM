from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config


@dataclass(slots=True)
class Aggregation:
    Q1: list[tuple[str, str]]
    Q2: list[tuple[str, str]]
    Q3: list[tuple[str, str]]
    E1: dict[tuple[str, str], frozenset[tuple[str, str]]]
    E2: dict[tuple[str, str], frozenset[tuple[str, str]]]
    covers1: dict[tuple[str, str], tuple[frozenset[str], ...]]
    covers2: dict[tuple[str, str], tuple[frozenset[str], ...]]
    representative: dict[tuple[str, str], tuple[str, str]]
    direct_representative: dict[tuple[str, str], tuple[str, str]]
    pt_representative: dict[tuple[str, str], tuple[str, str]]
    joint_direct: dict[tuple[str, str], tuple[str, str]]
    joint_pt: dict[tuple[str, str], tuple[str, str]]
    merged: int


@dataclass(slots=True)
class AggregatedFlows:
    direct: dict[tuple[str, str], float]
    pt: dict[tuple[str, str], float]
    joint: dict[tuple[str, str], float]


@dataclass(slots=True)
class ModelData:
    J: list[str]
    F: dict[tuple[str, str], float]
    trips: pd.DataFrame
    near_pt: dict[str, bool]
    aggregation: Aggregation


def _clean(df: pd.DataFrame, *columns: str) -> None:
    for column in columns:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)


def _numeric(df: pd.DataFrame, *columns: str) -> None:
    df[list(columns)] = df[list(columns)].apply(pd.to_numeric, errors="coerce")


@cache
def _boundary(city: str):
    folder, geoid = config.CITIES[city]["boundary"]
    path = next((config.DATA_ROOT / city / folder).rglob("*.shp"))
    gdf = gpd.read_file(path).to_crs(4326)
    return gdf.loc[gdf["GEOID"].astype(str).str.zfill(len(geoid)).eq(geoid), "geometry"].union_all()


def _inside(df: pd.DataFrame, lat: str, lon: str) -> np.ndarray:
    points = gpd.GeoSeries(gpd.points_from_xy(df[lon], df[lat]), crs=4326)
    return points.covered_by(_boundary(config.CITY)).to_numpy()


EARTH_RADIUS_M = 6_371_000.0


def _great_circle_distance_m(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_rad, right_rad = np.radians(left), np.radians(right)
    lat1, lon1 = left_rad[:, 0], left_rad[:, 1]
    lat2, lon2 = right_rad[:, 0], right_rad[:, 1]
    dlat, dlon = lat2 - lat1, lon2 - lon1
    haversine = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))


def radius_neighbors(query: np.ndarray, reference: np.ndarray, radius: float) -> list[list[int]]:
    query_rad, reference_rad = np.radians(query), np.radians(reference)

    def xyz(points):
        lat, lon = points[:, 0], points[:, 1]
        return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    chord = 2 * np.sin(radius / (2 * EARTH_RADIUS_M))
    return cKDTree(xyz(reference_rad)).query_ball_point(xyz(query_rad), chord)


def annulus_neighbors(
    query: np.ndarray,
    reference: np.ndarray,
    min_radius: float,
    max_radius: float,
) -> list[list[int]]:
    if not 0 <= min_radius <= max_radius:
        raise ValueError("Expected 0 <= min_radius <= max_radius")

    within_max = radius_neighbors(query, reference, max_radius)
    result = []
    for point, indices in zip(query, within_max):
        if not indices:
            result.append([])
            continue
        candidate_points = reference[np.asarray(indices)]
        repeated_point = np.repeat(point[None, :], len(indices), axis=0)
        distances = _great_circle_distance_m(repeated_point, candidate_points)
        result.append([index for index, distance in zip(indices, distances) if distance >= min_radius])
    return result


def load_bss() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "start_station_id", "start_lat", "start_lng",
        "end_station_id", "end_lat", "end_lng",
    ]
    trips = pd.read_csv(
        config.BSS_PATH,
        usecols=columns,
        dtype={"start_station_id": str, "end_station_id": str},
    )
    _clean(trips, "start_station_id", "end_station_id")
    _numeric(trips, "start_lat", "start_lng", "end_lat", "end_lng")

    starts = trips[["start_station_id", "start_lat", "start_lng"]].set_axis(
        ["station_id", "lat", "lon"], axis=1
    )
    ends = trips[["end_station_id", "end_lat", "end_lng"]].set_axis(
        ["station_id", "lat", "lon"], axis=1
    )
    stations = pd.concat([starts, ends], ignore_index=True).dropna().drop_duplicates("station_id")
    before = len(stations)
    stations = stations[_inside(stations, "lat", "lon")].reset_index(drop=True)
    valid_trips = trips.dropna(subset=columns).reset_index(drop=True)

    print(
        f"  BSS candidate stations: {before:,} before boundary -> "
        f"{len(stations):,} inside {config.CITY_NAME}"
    )
    print(f"  BSS trips: {len(trips):,} raw -> {len(valid_trips):,} valid for evaluation")
    return stations, valid_trips


def _mapped_stops(path) -> tuple[pd.DataFrame, dict[str, str]]:
    raw = pd.read_csv(path, dtype={"stop_id": str, "parent_station": str})
    raw["parent_station"] = raw.get("parent_station", pd.Series(pd.NA, index=raw.index))
    raw["location_type"] = raw.get("location_type", 0)
    _clean(raw, "stop_id", "parent_station")
    _numeric(raw, "stop_lat", "stop_lon", "location_type")
    mapping = dict(zip(raw["stop_id"], raw["parent_station"].fillna(raw["stop_id"])))

    stops = raw[raw["stop_id"].notna() & raw["location_type"].fillna(0).isin([0, 1])].copy()
    stops["mapped_id"] = stops["parent_station"].fillna(stops["stop_id"])
    lookup = stops.set_index("stop_id")[["stop_name", "stop_lat", "stop_lon"]]
    for source, target in [("stop_name", "name"), ("stop_lat", "lat"), ("stop_lon", "lon")]:
        stops[target] = stops["mapped_id"].map(lookup[source]).fillna(stops[source])

    stops = stops[["mapped_id", "name", "lat", "lon"]].set_axis(
        ["stop_id", "stop_name", "stop_lat", "stop_lon"], axis=1
    )
    return stops.dropna().drop_duplicates("stop_id").reset_index(drop=True), mapping


def _minutes(series: pd.Series) -> pd.Series:
    parts = series.astype("string").str.split(":", expand=True).apply(pd.to_numeric, errors="coerce")
    return parts[0] * 60 + parts[1] + parts[2] / 60


def _reachable_pairs(path, mapping: dict[str, str], valid_ids: set[str]) -> set[tuple[str, str]]:
    """Return directed stop pairs reachable on one GTFS trip, without transfers."""
    columns = [
        "trip_id", "arrival_time", "departure_time", "stop_id",
        "stop_sequence", "pickup_type", "drop_off_type",
    ]
    times = pd.read_csv(path, usecols=columns, dtype={"trip_id": str, "stop_id": str})
    _clean(times, "trip_id", "stop_id")
    _numeric(times, "stop_sequence", "pickup_type", "drop_off_type")
    times[["pickup_type", "drop_off_type"]] = times[["pickup_type", "drop_off_type"]].fillna(0)
    times["stop_id"] = times["stop_id"].map(mapping)
    times["arrival"] = _minutes(times["arrival_time"].fillna(times["departure_time"]))
    times["departure"] = _minutes(times["departure_time"].fillna(times["arrival_time"]))
    times = times[
        times["trip_id"].notna()
        & times["stop_id"].isin(valid_ids)
        & times[["stop_sequence", "arrival", "departure"]].notna().all(axis=1)
    ].sort_values(["trip_id", "stop_sequence"])

    pairs = set()
    for _, group in times.groupby("trip_id", sort=False):
        rows = list(group.itertuples(index=False))
        for i, origin in enumerate(rows):
            if origin.pickup_type == 1:
                continue
            for destination in rows[i + 1:]:
                duration = destination.arrival - origin.departure
                if duration > config.T_PT_MAX_MIN:
                    break
                if duration >= 0 and origin.stop_id != destination.stop_id and destination.drop_off_type != 1:
                    pairs.add((origin.stop_id, destination.stop_id))
    return pairs


def load_pt() -> tuple[pd.DataFrame, set[tuple[str, str]]]:
    frames, feeds = [], []
    for name, stops_path, times_path in config.PT_FEEDS:
        stops, mapping = _mapped_stops(stops_path)
        stops = stops[_inside(stops, "stop_lat", "stop_lon")].copy()
        stops["type"] = name
        frames.append(stops)
        feeds.append((name, times_path, mapping))
        print(f"  {name} PT stops in {config.CITY_NAME}: {len(stops):,}")

    stops = pd.concat(frames, ignore_index=True).drop_duplicates("stop_id").reset_index(drop=True)
    valid_ids, reachable = set(stops["stop_id"]), set()
    print(f"  PT stops total: {len(stops):,}")

    for name, path, mapping in feeds:
        before = len(reachable)
        reachable |= _reachable_pairs(path, mapping, valid_ids)
        print(f"  {name}: {len(reachable) - before:,} reachable stop pairs added")

    print(f"  PT reachability C: {len(reachable):,} directed pairs total")
    return stops, reachable


def load_od() -> pd.DataFrame:
    xwalk = pd.read_csv(
        config.XWALK_PATH,
        usecols=["tabblk2020", "blklatdd", "blklondd"],
        dtype={"tabblk2020": str},
    )
    _clean(xwalk, "tabblk2020")
    _numeric(xwalk, "blklatdd", "blklondd")
    xwalk = xwalk.dropna().drop_duplicates("tabblk2020")
    xwalk = xwalk[_inside(xwalk, "blklatdd", "blklondd")].reset_index(drop=True)
    block_ids = set(xwalk["tabblk2020"])

    parts = []
    for chunk in pd.read_csv(
        config.OD_PATH,
        usecols=["h_geocode", "w_geocode", "S000"],
        dtype={"h_geocode": str, "w_geocode": str},
        chunksize=500_000,
    ):
        _clean(chunk, "h_geocode", "w_geocode")
        _numeric(chunk, "S000")
        chunk = chunk[
            chunk["h_geocode"].isin(block_ids)
            & chunk["w_geocode"].isin(block_ids)
            & chunk["S000"].gt(0)
        ]
        if not chunk.empty:
            parts.append(chunk)

    if not parts:
        raise ValueError(f"No positive home-to-work OD pairs inside {config.CITY_NAME}")

    od = pd.concat(parts, ignore_index=True).rename(
        columns={"h_geocode": "origin_id", "w_geocode": "dest_id", "S000": "flow"}
    )
    origins = xwalk.rename(
        columns={"tabblk2020": "origin_id", "blklatdd": "origin_lat", "blklondd": "origin_lon"}
    )
    destinations = xwalk.rename(
        columns={"tabblk2020": "dest_id", "blklatdd": "dest_lat", "blklondd": "dest_lon"}
    )
    od = od.merge(origins, on="origin_id").merge(destinations, on="dest_id").reset_index(drop=True)
    before_distance_filter = len(od)
    od["od_distance_m"] = _great_circle_distance_m(
        od[["origin_lat", "origin_lon"]].to_numpy(),
        od[["dest_lat", "dest_lon"]].to_numpy(),
    )
    od = od[od["od_distance_m"].ge(config.D_OD_MIN)].reset_index(drop=True)
    print(
        f"  LODES blocks in {config.CITY_NAME}: {len(xwalk):,}; "
        f"home-to-work OD pairs: {before_distance_filter:,} positive inside boundary "
        f"-> {len(od):,} at least {config.D_OD_MIN:g} m apart"
    )
    return od


def build_coverage_sets(od: pd.DataFrame, bss: pd.DataFrame, pt: pd.DataFrame, C):
    bss_ids, pt_ids = bss["station_id"].tolist(), pt["stop_id"].tolist()
    bss_xy = bss[["lat", "lon"]].to_numpy()
    pt_xy = pt[["stop_lat", "stop_lon"]].to_numpy()
    origins = od.drop_duplicates("origin_id")[["origin_id", "origin_lat", "origin_lon"]]
    destinations = od.drop_duplicates("dest_id")[["dest_id", "dest_lat", "dest_lon"]]
    destination_ids = destinations["dest_id"].tolist()
    origin_xy = origins[["origin_lat", "origin_lon"]].to_numpy()
    destination_xy = destinations[["dest_lat", "dest_lon"]].to_numpy()

    origin_neighbors = radius_neighbors(origin_xy, bss_xy, config.R_WALK_BSS)
    destination_neighbors = radius_neighbors(destination_xy, bss_xy, config.R_WALK_BSS)
    N_o = dict(zip(origins["origin_id"], ([bss_ids[i] for i in row] for row in origin_neighbors)))
    N_d = dict(zip(destinations["dest_id"], ([bss_ids[i] for i in row] for row in destination_neighbors)))
    Q = list(zip(od["origin_id"], od["dest_id"]))

    direct_cycle = annulus_neighbors(
        bss_xy, bss_xy, config.R_RIDE_MIN, config.R_RIDE_DIR
    )
    direct_reach = {bss_ids[i]: {bss_ids[k] for k in row} for i, row in enumerate(direct_cycle)}
    P = {
        q: [(j, m) for j in N_o[q[0]] for m in N_d[q[1]] if m in direct_reach[j]]
        for q in Q
    }
    print(
        f"  P_dir_q: {sum(bool(v) for v in P.values()):,}/{len(Q):,} OD pairs covered "
        f"with BSS legs in [{config.R_RIDE_MIN:g}, {config.R_RIDE_DIR:g}] m"
    )

    bss_pt = radius_neighbors(bss_xy, pt_xy, config.R_WALK_PT)
    pt_dest = radius_neighbors(pt_xy, destination_xy, config.R_WALK_BSS)
    destinations_by_pt = {
        pt_ids[i]: {destination_ids[k] for k in row}
        for i, row in enumerate(pt_dest)
    }
    reachable_pt = defaultdict(set)
    for start, end in C:
        reachable_pt[start].add(end)

    pt_bss_by_destination = defaultdict(set)
    for i, station in enumerate(bss_ids):
        reached = set()
        for stop_index in bss_pt[i]:
            for end in reachable_pt.get(pt_ids[stop_index], ()):
                reached.update(destinations_by_pt.get(end, ()))
        for destination in reached:
            pt_bss_by_destination[destination].add(station)

    pt_cycle = annulus_neighbors(
        bss_xy, bss_xy, config.R_RIDE_MIN, config.R_RIDE_PT
    )
    cycle_reach = {bss_ids[i]: {bss_ids[k] for k in row} for i, row in enumerate(pt_cycle)}
    S, M = {}, {}
    for q in Q:
        valid_intermediaries = pt_bss_by_destination.get(q[1], set())
        origins_with_hop = []
        for j in N_o[q[0]]:
            intermediaries = sorted(cycle_reach[j] & valid_intermediaries)
            if intermediaries:
                M[(q, j)] = intermediaries
                origins_with_hop.append(j)
        S[q] = origins_with_hop

    print(
        f"  S_pt_q: {sum(bool(v) for v in S.values()):,}/{len(Q):,} OD pairs with a PT-hop option "
        f"and BSS legs in [{config.R_RIDE_MIN:g}, {config.R_RIDE_PT:g}] m"
    )
    print(f"  M_q entries: {len(M):,}")
    return P, S, M


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _edges(pairs) -> frozenset[tuple[str, str]]:
    return frozenset(
        _pair(str(a), str(b))
        for a, b in pairs
        if str(a) != str(b)
    )


def _get_minimal_covers(edges, current=frozenset()):
    if not edges:
        return {current}
    u, v = edges[0]

    # Branch 1: include u in the cover
    covers_u = _get_minimal_covers([e for e in edges if u not in e], current | {u})
    # Branch 2: include v in the cover
    covers_v = _get_minimal_covers([e for e in edges if v not in e], current | {v})

    return covers_u | covers_v


def _covers(candidates, edges) -> tuple[frozenset[str], ...]:
    if not edges:
        return tuple()

    all_covers = _get_minimal_covers(list(edges))

    minimal = []
    for c in sorted(all_covers, key=len):
        if not any(m <= c for m in minimal):
            minimal.append(c)
    return tuple(minimal)


def precompute_aggregation(Q, P, S, M) -> Aggregation:
    direct_rep_by_signature = {}
    pt_rep_by_signature = {}
    joint_rep_by_signature = {}

    representative = {}
    direct_representative = {}
    pt_representative = {}
    cover_candidates_1, cover_candidates_2 = defaultdict(list), defaultdict(list)

    for q in Q:
        direct = _edges(P.get(q, ()))
        pt = _edges((j, i) for j in S.get(q, ()) for i in M.get((q, j), ()))

        joint_rep = joint_rep_by_signature.setdefault((direct, pt), q)
        representative[q] = joint_rep

        if direct:
            direct_rep = direct_rep_by_signature.setdefault(direct, q)
            direct_representative[q] = direct_rep
            pairs = P[q]
            cover_candidates_1[direct_rep] += [
                {j for j, _ in pairs},
                {m for _, m in pairs},
            ]

        if pt:
            pt_rep = pt_rep_by_signature.setdefault(pt, q)
            pt_representative[q] = pt_rep
            origins = S[q]
            cover_candidates_2[pt_rep] += [
                set(origins),
                {i for j in origins for i in M[q, j]},
            ]

    Q1 = list(direct_rep_by_signature.values())
    Q2 = list(pt_rep_by_signature.values())

    E1 = {rep: signature for signature, rep in direct_rep_by_signature.items()}
    E2 = {rep: signature for signature, rep in pt_rep_by_signature.items()}
    covers1 = {rep: _covers(cover_candidates_1[rep], E1[rep]) for rep in Q1}
    covers2 = {rep: _covers(cover_candidates_2[rep], E2[rep]) for rep in Q2}

    Q3 = []
    joint_direct = {}
    joint_pt = {}
    for (direct, pt), joint_rep in joint_rep_by_signature.items():
        if direct and pt:
            Q3.append(joint_rep)
            joint_direct[joint_rep] = direct_rep_by_signature[direct]
            joint_pt[joint_rep] = pt_rep_by_signature[pt]

    return Aggregation(
        Q1=Q1,
        Q2=Q2,
        Q3=Q3,
        E1=E1,
        E2=E2,
        covers1=covers1,
        covers2=covers2,
        representative=representative,
        direct_representative=direct_representative,
        pt_representative=pt_representative,
        joint_direct=joint_direct,
        joint_pt=joint_pt,
        merged=len(Q) - len(list(joint_rep_by_signature.values()))
    )


def aggregate_flows(flows, aggregation: Aggregation) -> AggregatedFlows:
    direct = defaultdict(float)
    pt = defaultdict(float)
    joint = defaultdict(float)

    for q, joint_rep in aggregation.representative.items():
        flow = flows[q]
        direct_rep = aggregation.direct_representative.get(q)
        pt_rep = aggregation.pt_representative.get(q)

        if direct_rep is not None:
            direct[direct_rep] += flow
        if pt_rep is not None:
            pt[pt_rep] += flow
        if direct_rep is not None and pt_rep is not None:
            joint[joint_rep] += flow

    return AggregatedFlows(dict(direct), dict(pt), dict(joint))


def build_model_data() -> ModelData:
    bss, trips = load_bss()
    pt, C = load_pt()
    od = load_od()
    P, S, M = build_coverage_sets(od, bss, pt, C)

    used = {station for pairs in P.values() for pair in pairs for station in pair}
    used.update(station for stations in S.values() for station in stations)
    used.update(station for stations in M.values() for station in stations)
    bss = bss[bss["station_id"].isin(used)].reset_index(drop=True)
    J = bss["station_id"].tolist()
    Q = list(zip(od["origin_id"], od["dest_id"]))
    active = [q for q in Q if P[q] or S[q]]
    active_set = set(active)

    F = {
        (row.origin_id, row.dest_id): float(row.flow)
        for row in od.itertuples()
        if (row.origin_id, row.dest_id) in active_set
    }

    print(
        f"  Active OD pairs after feasibility pruning: {len(active):,}/{len(Q):,} "
        f"({len(Q) - len(active):,} cannot achieve either tier)"
    )
    aggregation = precompute_aggregation(active, P, S, M)

    candidate = set(J)
    trips = trips[
        trips["start_station_id"].isin(candidate) & trips["end_station_id"].isin(candidate)
    ].reset_index(drop=True)
    near = radius_neighbors(
        bss[["lat", "lon"]].to_numpy(), pt[["stop_lat", "stop_lon"]].to_numpy(), config.R_WALK_PT)
    A_pt = dict(zip(J, map(bool, near)))

    print(
        f"\n--- Model data ready for {config.CITY_NAME}: "
        f"|J|={len(J):,}, |A^pt|={sum(A_pt.values()):,}, "
        f"|Q1|={len(aggregation.Q1):,}, "
        f"|Q2|={len(aggregation.Q2):,}, "
        f"|Q3|={len(aggregation.Q3):,} ---\n"
    )

    return ModelData(J, F, trips, A_pt, aggregation)
