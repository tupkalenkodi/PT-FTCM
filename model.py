import math

import gurobipy as gp
from gurobipy import GRB

import config
from preprocess import ModelData, aggregate_flows


def solve(data: ModelData, flows, w1: float, w2: float) -> tuple[float | None, list[str], float]:
    assert 1 <= w1 <= w2
    assert 0 <= config.ALPHA <= 1

    aggregation = data.aggregation
    F = aggregate_flows(flows, aggregation)
    Q1, Q2, Q3 = aggregation.Q1, aggregation.Q2, aggregation.Q3

    env, model = gp.Env(empty=True), None
    try:
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.Model("PT_FTCM", env=env)

        for name, value in config.GUROBI_PARAMS.items():
            if name != "OutputFlag":
                model.setParam(name, value)
        model.setParam("OutputFlag", config.GUROBI_PARAMS.get("OutputFlag", 1))

        x = model.addVars(data.J, vtype=GRB.BINARY, name="x")

        y1 = model.addVars(Q1, lb=0, ub=1, name="y1")
        y2 = model.addVars(Q2, lb=0, ub=1, name="y2")
        y3 = model.addVars(Q3, lb=0, ub=1, name="y3")

        model.setObjective(
            gp.quicksum(F.direct[q] * y1[q] for q in Q1)
            + gp.quicksum(F.pt[q] * (w1 - 1) * y2[q] for q in Q2)
            + gp.quicksum(F.joint[q] * (w2 - w1) * y3[q] for q in Q3),
            GRB.MAXIMIZE,
        )

        model.addConstr(gp.quicksum(x[j] for j in data.J) == math.floor(config.ALPHA * len(data.J)))

        for q in Q1:
            for cover in aggregation.covers1[q]:
                model.addConstr(y1[q] <= gp.quicksum(x[j] for j in cover))

        for q in Q2:
            for cover in aggregation.covers2[q]:
                model.addConstr(y2[q] <= gp.quicksum(x[j] for j in cover))

        for q in Q3:
            model.addConstr(y3[q] <= y1[aggregation.joint_direct[q]])
            model.addConstr(y3[q] <= y2[aggregation.joint_pt[q]])

        model.optimize()
        if model.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT) or not model.SolCount:
            return None, [], model.Runtime

        return model.ObjVal, [j for j in data.J if x[j].X > 0.5], model.Runtime

    finally:
        if model is not None:
            model.dispose()
        env.dispose()
