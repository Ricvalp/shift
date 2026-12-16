"""Matched label generation in standardized coordinates. No simulator imports or gates."""

import gzip
from functools import partial
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from ..artifacts import Journal
from ..design import slices
from ..geometry import Options, solve
from ..io import atomic, encode, digest, seed, read_json, write_json, sha256
from .calibration import distances
from .ccil import predecessor
from .models import frozen, rollout
from .coordinates import errors


def inf(v):
    return float(np.max(np.abs(v)))


class Teachers:
    def __init__(self, wm, device, cfg, ep):
        self.cfg, self.ep, self.device = cfg, ep, device
        self.net, self.scale = frozen(wm / "model.pt", cfg, device, wm=True)
        self.limits = read_json(wm / "calibration.json")["limits"]
        with np.load(wm / "calibration.npz") as data:
            self.tree = cKDTree(data["reference"])
        options = Options(**cfg["solver"])
        self.options = options.strict() if cfg["strict"] else options
        self.anchors = {}

    def roll(self, h, u):
        self.calls += len(u)
        return rollout(self.net, h, u)

    def support(self, path, u):
        return distances(self.tree, np.column_stack((path[:-1], u)))

    def source(self, t):
        if t not in self.anchors:
            ep, s = self.ep, self.scale
            prefix, block, suffix = slices(t, len(ep.actions))
            pe = s.a(ep.actions[prefix])
            h = s.h(ep.history(t))
            ue = s.a(ep.actions[block])
            recorded = s.h([ep.history(j) for j in range(t + 4, t + 21)])
            anchor = self.roll(h, np.concatenate([pe, ue]))
            self.anchors[t] = h, pe, ue, ep.actions[suffix], recorded, anchor
        return self.anchors[t]

    def correction(self, slot, method, condition, metrics, reasons):
        cfg, s = self.cfg, self.scale
        t = slot["t"]
        before = perf_counter()
        h, pe, ue, suffix, recorded, anchor = self.source(t)
        metrics.update(
            shared_anchor_calls=self.calls, shared_anchor_seconds=perf_counter() - before
        )
        self.calls = 0
        prop = slot["proposals"][condition]
        p = s.a(prop["applied"])
        query_path = self.roll(h, p)
        query = query_path[-1]
        if inf(query - s.h(prop["query"])) > 1e-9:
            raise ValueError("Frozen proposal replay changed")
        target = anchor[-1]
        plain = self.roll(query, ue)
        ae = inf(target - recorded[8])
        qe = inf(anchor[4] - recorded[0])
        base = inf(plain[-1] - target)
        drift = inf(query - anchor[4])
        support = self.support(query_path, p)

        def raw(x):
            return s.h(x, inv=True)

        query_raw = raw(query)
        query_raw[-2:] = prop["applied"][-1]
        metrics.update(
            query_error=qe,
            anchor_error=ae,
            unchanged_error=base,
            drift=drift,
            query_raw=query_raw,
            target_raw=raw(target),
            replay_query_raw=errors(raw(anchor[4]), raw(recorded[0]), s),
            replay_endpoint_raw=errors(raw(target), raw(recorded[8]), s),
            prefix_d5=support,
        )
        if drift <= cfg["min_drift"]:
            reasons.append("no_drift")
        if qe > self.limits["4"] or ae > self.limits["12"]:
            reasons.append("anchor")
        if max(support) > self.limits["support"]:
            reasons.append("support_prefix")
        if np.any(np.asarray(prop["applied"]) < 0) or np.any(np.asarray(prop["applied"]) > 512):
            raise ValueError("Stored prefix out of bounds")
        # Always attempt the solve, even after an independent gate failure.
        result = solve(
            self.net,
            h,
            pe,
            p,
            ue,
            method,
            device=self.device,
            options=self.options,
            bounds=(s.a([0, 0]), s.a([512, 512])),
        )
        metrics["solver"] = result.diagnostics
        if not result.ok:
            reasons.append(result.reason)
            reasons.extend(result.diagnostics.get("failure", {}).get("reasons", []))
            return None
        u = s.a(result.u, inv=True)
        # Exact structural equality is retained in physical units too.
        if not np.array_equal(result.u[-1], ue[-1]):
            raise ValueError("Solver lost structural command equality")
        u[-1] = self.ep.actions[t + 11]
        chunk = np.vstack((u, suffix))
        path = self.roll(query, s.a(chunk))
        err = inf(path[8] - target)
        metrics.update(
            endpoint=err,
            endpoint_residual=path[8] - target,
            endpoint_raw=errors(raw(path[8]), raw(target), s),
            improvement=base - err,
            change_px=inf(u - self.ep.actions[t + 4 : t + 12]),
            predicted={
                k: dict(
                    unchanged=errors(raw(plain[k]), raw(target if k == 8 else anchor[4 + k]), s),
                    corrected=errors(raw(path[k]), raw(anchor[4 + k]), s),
                )
                for k in (4, 8)
            },
        )
        if err > self.options.endpoint_tol or not np.array_equal(path[8, -2:], target[-2:]):
            reasons.append("endpoint")
        if base - err < cfg["improvement"]:
            reasons.append("improvement")
        self.check(path, chunk, recorded, 8, "suffix_20", metrics, reasons)
        return dict(h=query_raw, chunk=chunk)

    def check(self, path, chunk, recorded, first, gate, metrics, reasons):
        cfg, s = self.cfg, self.scale
        u = s.a(chunk)
        support = self.support(path, u)
        deviation = inf(u - recorded[1:, -2:])
        residual = path[first + 1 :] - recorded[first + 1 :]
        metrics.update(
            support=support,
            action_change=deviation,
            suffix=inf(residual),
            suffix_per_step=np.max(abs(residual), axis=1),
            suffix_raw=errors(s.h(path[-1], True), s.h(recorded[-1], True), s),
        )
        if not np.isfinite(chunk).all() or np.any(chunk < 0) or np.any(chunk > 512):
            reasons.append("bounds")
        if deviation > cfg["max_action_delta"]:
            reasons.append("action_deviation")
        if max(support) > self.limits["support"]:
            reasons.append("support")
        if inf(residual) > self.limits[gate]:
            reasons.append("suffix")

    def ccil(self, slot, metrics, reasons):
        cfg, s = self.cfg, self.scale
        q = slot["t"] + 4
        recorded = s.h([self.ep.history(j) for j in range(q, q + 17)])
        expert = self.ep.actions[q : q + 16]
        nominal = self.roll(recorded[0], s.a(expert[:1]))[-1]
        noise = np.random.default_rng(seed("ccil", slot["noise"])).normal(0, cfg["ccil_std"], 2)
        requested = expert[0] + noise * s.scale[-2:]
        disturbed = np.clip(requested, *cfg["bounds"])
        synthetic, log = predecessor(self.net, recorded[0], s.a(disturbed), nominal, cfg)
        chunk = np.vstack((disturbed, expert[1:]))
        path = self.roll(synthetic, s.a(chunk))
        # Deliberately omit the last-action coordinates from this successor constraint.
        error = inf(path[1, :10] - nominal[:10])
        raw_h = s.h(synthetic, True)
        replay = inf(nominal - recorded[1])
        metrics.update(
            solver=log,
            noise=noise,
            saturated=requested != disturbed,
            endpoint=error,
            query_error=replay,
            predecessor=raw_h,
            endpoint_raw=errors(s.h(path[1], True), s.h(nominal, True), s),
            command_gap=path[1, 10:] - nominal[10:],
            improvement_gate="inapplicable",
        )
        if not log["success"]:
            reasons.append("optimization")
        if np.array_equal(expert[0], disturbed):
            reasons.append("no_disturbance")
        if error > self.options.endpoint_tol:
            reasons.append("successor")
        if replay > self.limits["1"]:
            reasons.append("anchor")
        if (
            not np.isfinite(raw_h).all()
            or np.any(raw_h[:4] < 0)
            or np.any(raw_h[:4] > 512)
            or abs(raw_h[4] - raw_h[9]) >= np.pi
            or log["shift_inf"] > cfg["ccil_radius"]
        ):
            reasons.append("predecessor")
        self.check(path, chunk, recorded, 1, "suffix_16", metrics, reasons)
        raw_h[5:] = self.ep.history(q)[5:]
        return dict(h=raw_h, chunk=chunk)

    def attempt(self, slot, method, condition):
        start = perf_counter()
        self.calls = 0
        metrics, reasons = {}, []
        try:
            label = (
                self.ccil(slot, metrics, reasons)
                if method == "ccil"
                else self.correction(slot, method, condition, metrics, reasons)
            )
        except (FloatingPointError, np.linalg.LinAlgError) as err:
            label = None
            reasons.append("nonfinite")
            metrics["error"] = str(err)
        solver = metrics.get("solver", {})
        return dict(
            label=label,
            accepted=not reasons,
            reasons=list(dict.fromkeys(reasons)),
            primary=reasons[0] if reasons else "accepted",
            metrics=metrics,
            seconds=perf_counter() - start - metrics.get("shared_anchor_seconds", 0.0),
            model_calls=self.calls + solver.get("model_calls", 0),
            derivative_calls=solver.get("derivative_calls", 0),
        )


def generate(cfg, out, device, ep, wm, bank, span, screen):
    teacher = Teachers(wm, device, cfg, ep)
    proposals = read_json(bank / "bank.json")
    if proposals["parents"]["wm"] != sha256(wm / "model.pt"):
        raise ValueError("Wrong dynamics parent")
    journal = Journal(out / "journal" / "labels.jsonl")
    attempts = []
    methods = ["lift", "direct"]
    if screen and cfg["fixed_diagnostic"]:
        methods.append("fixed")
    for slot in proposals["slots"][slice(*span)]:
        schedules = [(c, g) for c in cfg["conditions"] for g in methods] + [("shared", "ccil")]
        # Counterbalance cold-start and caching costs without changing any draws.
        np.random.default_rng(seed("teacher-order", slot["noise"])).shuffle(schedules)
        for cond, method in schedules:
            pid = slot["pair"] if cond == "shared" else slot["proposals"][cond]["id"]
            ident = digest([pid, method])
            result = journal.get(ident, partial(teacher.attempt, slot, method, cond))
            attempts.append(
                dict(
                    id=ident,
                    proposal=pid,
                    draw=slot["draw"],
                    phase=slot["phase"],
                    t=slot["t"],
                    method=method,
                    condition=cond,
                    **result,
                )
            )
    if len(journal.rows) != len(attempts) or len({a["id"] for a in attempts}) != len(attempts):
        raise ValueError("Duplicate or stale attempts")
    # Keep every detailed iteration trace locally. The compact attempts table
    # retains spectra, aggregate cost, decision metrics and usable labels.
    traces = {}
    for row in attempts:
        log = row["metrics"].get("solver", {})
        traces[row["id"]] = {k: log.pop(k) for k in ("trace", "optimizer_trace") if k in log}
    with atomic(out / "solver-traces.json.gz") as tmp:
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(encode(traces))
    write_json(out / "attempts.json", dict(parents=proposals["parents"], rows=attempts))
