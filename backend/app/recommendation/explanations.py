"""Plain-language explanation built only from computed numbers."""
from ..schemas.optimization import DIRECTIONS, UNITS, OptimizationResult


def explain(rec_id: str, opt: OptimizationResult, assumed_share: float, time_kind: str) -> list[str]:
    ev = opt.objectives
    row = {r.route_id: r for r in ev.routes}
    score = {s.route_id: s for s in opt.scores}
    n = len(ev.routes)
    q = opt.qiea
    lines = [f"{rec_id} was selected by the QIEA (seed {q.seed}, {q.evaluations} fitness evaluations, "
             f"{q.generations_run} generations, stop reason: {q.stop_reason}) from {n} candidate route(s)."]
    if n == 1:
        lines.append("It is the only feasible candidate, so there is nothing to trade off.")
    s = score[rec_id]
    lines.append("It is Pareto-optimal: no other candidate is at least as good on every active objective."
                 if s.pareto_rank == 0 else
                 f"It is not Pareto-optimal (front {s.pareto_rank}), but it had the best fitness key among the "
                 "routes the QIEA measured.")
    w = ", ".join(f"{k} {v:.0%}" for k, v in ev.weights.items())
    lines.append(f"Active objectives and weights: {w}.")
    for name in ev.active:
        val = row[rec_id].values[name].value
        vals = [r.values[name].value for r in ev.routes]
        best = min(vals) if DIRECTIONS[name] == "min" else max(vals)
        unit = UNITS[name]
        if abs(val - best) < 1e-9 * max(1.0, abs(best)):
            lines.append(f"{name}: {val:.2f} {unit} - best among candidates." if n > 1 else f"{name}: {val:.2f} {unit}.")
        else:
            gap = abs(val - best) / abs(best) * 100 if best else float("inf")
            lines.append(f"{name}: {val:.2f} {unit} - {gap:.1f}% {'above' if DIRECTIONS[name] == 'min' else 'below'} "
                         f"the best candidate ({best:.2f}).")
    for name, why in ev.excluded.items():
        lines.append(f"Objective '{name}' was NOT used: {why}.")
    for name in ev.non_discriminating:
        lines.append(f"Objective '{name}' is identical across candidates, so it did not influence the ranking.")
    ws = opt.baselines["weighted_sum"].best_route_id
    if ws != rec_id:
        lines.append(f"The weighted-sum baseline would have chosen {ws} instead (different scalarisation).")
    return lines
