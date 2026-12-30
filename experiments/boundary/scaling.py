"""E1–E3. Independent precision profile, with one resumable job per window and radius."""

import gzip
from collections import defaultdict
from dataclasses import asdict
from math import fsum, log
from pathlib import Path
from time import perf_counter

import numpy as np

from rechunk.geometry import Options
from rechunk.geometry.linear import Failure, inf
from rechunk.io import atomic, encode, read_json, write_csv, write_json

from . import local_fixture
from .local_derivatives import SCALE, coefficients, directions, finite_circle, tape
from .local_fresh import projections, statistics

SLOTS = ["multiply_active", "long", "interior", "stress", "no_inward"]
NUMERICAL = (Failure, ArithmeticError, np.linalg.LinAlgError)


def tasks(pilot=False, biased=False):
    return ["fixture", "panel"] + [
        f"w{w}-j{j}" + suffix
        for suffix in (["", "-biased"] if biased else [""])
        for w in range(1 if pilot else len(SLOTS))
        for j in range(2 if pilot else 8)
    ]


def _orders(pilot, j):
    return [8] if pilot else [16, 32] if j in (0, 3, 7) else [16]


def _methods(biased):
    return ["shared", "constrained", "direct", "lift"] + (["waypoint"] if biased else [])


def estimate(pilot=False, biased=False):
    keys = tasks(pilot, biased)[2:]
    labels = pairs = 0
    for key in keys:
        for n in _orders(pilot, int(key[4])):
            # Both solver precisions, including each duplicated resolution.
            m = len(_methods(key.endswith("biased"))) * 2
            labels += n * m
            pairs += n * n * m
    return dict(
        **local_fixture.counts(pilot),
        panel_windows=50 * 4,
        scale_jobs=len(keys),
        label_solves_max=labels,
        fresh_pairs_max=pairs,
        fresh_solves_max=2 * pairs,
    )


def _choice(rows):
    """Predeclare five selectors using first-order conditioning only."""
    pool = [r for r in rows if r["eligible"]]

    def pick(candidates, stress=False):
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda r: (
                -r["active_count"] if stress else 0,
                r["condition"],
                -r["rho_lin"],
                r["B"],
                r["anchor"],
            ),
        )

    short = [r for r in pool if r["B"] <= 32 and r["active_count"] >= 2]
    long = [r for r in pool if r["B"] == 64]
    failed = [r for r in rows if r["inward"] is False]
    return [
        pick(short),
        pick([r for r in long if r["active_count"] >= 2]) or pick(long),
        pick([r for r in pool if r["active_count"] == 0]),
        pick([r for r in long if r["active_count"] >= 2], True),
        min(failed, key=lambda r: (-r["active_count"], r["B"], r["anchor"])) if failed else None,
    ]


def _panel(out, bank, data, calls):
    from .methods import Window, model

    anchors = {s["anchor"]: s for s in bank["starts"]}
    rows = []
    for a, s in sorted(anchors.items()):
        i, t = s["episode"], s["time"]
        for B in (8, 16, 32, 64):
            q = data["x"][i, t]
            u = data["u"][i, t : t + B]
            row = dict(
                anchor=a,
                time=t,
                episode_id=s["episode_id"],
                B=B,
                inward=None,
                eligible=False,
                active_count=int(np.sum(abs(u) >= 3 - 1e-10)),
            )
            try:
                w = Window(model(), q, u)
                diag = w.diagnostics()
                for metric in ("model_calls", "derivative_calls"):
                    calls[metric] += diag[metric]
                row.update(diag)
                reason = "ok"
                if diag["rank"] != 2 or (diag["condition"] or np.inf) > 1e6:
                    reason = "conditioning"
                elif not diag["inward"]:
                    reason = "no_inward" if diag["inward"] is False else "undetermined"
                elif (diag["rho_lin"] or 0.0) <= 1e-10:
                    reason = "no_linear_capacity"
                row.update(eligible=reason == "ok", reason=reason)
            except NUMERICAL as exc:
                row.update(reason=getattr(exc, "reason", str(exc)))
            rows.append(row)
    write_csv(out / "population.csv", rows)
    picked = _choice(rows)
    windows = []
    used = {}
    for slot, (name, row) in enumerate(zip(SLOTS, picked, strict=True)):
        if row is None:
            windows.append(dict(slot=slot, role=name, eligible=False, reason="no_window"))
            continue
        a, B = row["anchor"], row["B"]
        s = anchors[a]
        i, t = s["episode"], s["time"]
        q = data["x"][i, t]
        u = data["u"][i, t : t + B, 0]
        record = dict(**row, slot=slot, role=name, q=q, u=u)
        if (a, B) in used:
            record.update(eligible=False, reason="same_window", same_as=used[a, B])
        elif row["eligible"]:
            used[a, B] = slot
            try:
                w = Window(model(), q, u[:, None])
                calls["model_calls"] += B
                calls["derivative_calls"] += B
                calls["second_derivatives"] += B
                c = coefficients(q, u, w.blocks(), calls)
                # The finite physical comparator uses eight fresh atoms, never
                # quadrature extrema as a proxy for the continuous support.
                if row["active_count"] <= 10 and c["ok"]:
                    try:
                        c["finite"] = finite_circle(c, u, np.zeros(2))
                    except NUMERICAL as exc:
                        c["finite"] = dict(ok=False, reason=getattr(exc, "reason", str(exc)))
                else:
                    c["finite"] = dict(
                        ok=False, reason="dense_qp_budget" if c["ok"] else "derivative_check"
                    )
                write_json(out / f"coefficients-{slot}.json", c)
                record.update(derivatives_ok=c["ok"], centered=c["centered"], biased=c["biased"])
            except NUMERICAL as exc:
                record.update(
                    derivatives_ok=False, derivative_error=getattr(exc, "reason", str(exc))
                )
        windows.append(record)
    # No conditioning or solver success from the EERD table enters this file.
    write_json(
        out / "selection.json",
        dict(
            bank_id=bank.get("bank_id"),
            tau=bank["tau"],
            envelope=bank["envelope"],
            windows=windows,
            criteria="rank=2, condition <= 1e6, strict inward or interior, rho_lin > 1e-10. "
            "Lowest condition then highest capacity then horizon and anchor, except stress "
            "which first maximizes active count. No fallback after failed measurements.",
            directions="0.317 + 2 pi k/n in the scaled chart",
            historical_redraws=sum(s["redraws"] for s in bank["starts"]),
            historical_redrawn_starts=sum(s["redraws"] > 0 for s in bank["starts"]),
        ),
    )
    return [dict(study="panel", **r) for r in windows]


def _tolerances(e, fine):
    # Apply the floor BEFORE refinement. Otherwise a pair of identical
    # stopping rules can masquerade as agreement under tighter tolerances.
    requested = dict(
        endpoint=min(2e-11, 1e-5 * e**2),
        action=min(2e-9, 1e-4 * e**2),
        integration=min(1e-8, 5e-5 * e**2),
        constrained=e**2 / 100,
    )
    floors = dict(endpoint=2e-13, action=8e-13, integration=1e-11, constrained=1e-11)
    factor = 4 if fine else 1
    values = {k: max(x, floors[k]) / factor for k, x in requested.items()}
    return values, [k for k, x in requested.items() if x < floors[k]]


def _precision_flags(e, method):
    values, floors = _tolerances(e, True)
    keys = ["endpoint", "action"]
    # Fresh QPs use physical controls. The label solver uses v = U/3.
    # In the smooth controller the relative and absolute terms both
    # contribute, and |v| <= 1 on an accepted path.
    unit = 1 if method == "lift" else 3
    limit = max(values["endpoint"], unit * values["action"]) > 1e-3 * e**2
    if method == "constrained":
        keys.append("constrained")
        limit |= 3 * values["constrained"] > 0.1 * e**2
    elif method in ("lift", "shared", "waypoint"):
        keys.append("integration")
        limit |= 6 * values["integration"] > 0.1 * e**2
    return dict(
        tolerance_floors=",".join(k for k in keys if k in floors),
        precision_limited=bool(limit),
    )


def precision(e, fine):
    tol, _ = _tolerances(e, fine)
    return Options(
        endpoint_tol=tol["endpoint"],
        rtol=tol["integration"],
        atol=tol["integration"],
        stationarity_tol=tol["action"],
        max_step=0.05 if fine else 0.1,
        max_retries=14,
        max_repairs=20,
        compatibility_tol=1e-11,
        active_tol=1e-10,
        direct_ftol=1e-14,
    )


def _labels(w, kind, q, x, mean, reference, e, fine, calls):
    n, B = len(x), len(w.U)
    shared = kind in ("shared", "waypoint")
    method = "shared" if shared else kind
    waypoint = q + SCALE * e * mean if kind == "waypoint" else None
    step_tol = _tolerances(e, fine)[0]["constrained"]
    raw = []
    labels = dict(
        x=x,
        u=np.full((n, B), np.nan),
        ok=np.zeros(n, dtype=bool),
        slack=np.full(n, np.nan),
        psi=np.full((n, 3 * B), np.nan),
        peak_speed=np.full(n, np.nan),
        endpoint=np.full(n, np.nan),
        normal_error=np.full(n, np.nan),
        reason=np.full(n, "pending", dtype="U80"),
    )
    for k, target in enumerate(x):
        if shared and not reference["ok"]:
            labels["reason"][k] = "reference_" + str(reference["reason"])
            continue
        try:
            res = w.correct(
                target,
                method,
                reference=reference if shared else None,
                waypoint=waypoint,
                step_tol=step_tol,
            )
            diagnostics = res.diagnostics
            raw.append(dict(k=k, ok=res.ok, reason=res.reason, diagnostics=diagnostics))
            for metric in ("model_calls", "derivative_calls"):
                calls[metric] += diagnostics.get(metric, 0)
            labels["reason"][k] = res.reason
            if res.ok:
                labels["u"][k] = res.u.ravel()
                labels["slack"][k] = min(3 - inf(res.u), diagnostics.get("min_slack", 3.0))
                labels["ok"][k] = labels["slack"][k] >= 0.0
                if not labels["ok"][k]:
                    labels["reason"][k] = "outside_box"
        except NUMERICAL as exc:
            labels["reason"][k] = getattr(exc, "reason", str(exc))
    ii = np.flatnonzero(labels["ok"])
    if len(ii):
        t = tape(x[ii], labels["u"][ii], calls)
        labels["psi"][ii] = t.psi
        labels["peak_speed"][ii] = np.max(abs(t.path[:, :, 1]), axis=1)
        for k, r, D in zip(ii, t.end - w.nominal / SCALE, t.endpoint[:, :, 2:], strict=True):
            labels["endpoint"][k] = inf(r)
            labels["normal_error"][k] = inf(np.linalg.lstsq(D, r, rcond=None)[0])
            if inf(r) > w.options.endpoint_tol:
                labels["ok"][k] = False
                labels["reason"][k] = "endpoint"
    return labels, raw


def _precision_run(w, kind, q, x, mean, reference, e, fine, calls, envelope):
    labels, raw = _labels(w, kind, q, x, mean, reference, e, fine, calls)
    pairs = projections(labels, w.nominal / SCALE, w.options, calls, envelope)
    return labels, pairs, raw


def _measure(ctx, coarse, fine, kind, expert, deformation_target):
    e = ctx["eps"]
    labels, pairs, _ = fine
    old_labels, old_pairs, _ = coarse
    valid = labels["ok"]
    row = dict(ctx, method=kind, power=4, **statistics(pairs))
    row.update(_precision_flags(e, kind))
    row["available"] = row["eerd"] is not None
    issues = [*labels["reason"][~valid], *pairs["reason"][~pairs["ok"]]]
    row["reason"] = ",".join(sorted(set(map(str, issues)))) if issues else "ok"
    row.update(
        labels=valid.sum(),
        nominal_envelope=int((labels["ok"] & (labels["peak_speed"] <= ctx["envelope"])).sum()),
        path_slack=np.min(labels["slack"][valid]) if valid.any() else None,
        endpoint=np.max(labels["endpoint"][valid]) if valid.any() else None,
        normal_error=np.max(labels["normal_error"][valid]) if valid.any() else None,
        noise=True,
    )
    if not row["available"]:
        return row
    coef = row["eerd"] / e**4
    prediction = None
    shared = kind in ("shared", "waypoint")
    if shared and ctx.get("C_star") is not None and ctx["derivatives_ok"]:
        prediction = ctx["C_star"] + (ctx["straight_extra"] if kind == "shared" else 0)
    deformation = fsum(((labels["psi"] - expert) ** 2).ravel()) / (len(valid) * e**2)
    row.update(
        coefficient=coef,
        cost_per_eps4=row["cost_uncertainty"] / e**4,
        box_per_eps4=row["box_uncertainty"] / e**4,
        target=prediction,
        abs_difference=None if prediction is None else abs(coef - prediction),
        deformation=deformation,
        deformation_target=deformation_target if shared else None,
    )
    if old_pairs["ok"].all():
        old_coeff = statistics(old_pairs)["eerd"] / e**4
        coord = inf(old_labels["u"] - labels["u"]) / e**2
        fresh = inf(old_pairs["actions"] - pairs["actions"]) / e**2
        delta = abs(old_coeff - coef)
        row.update(
            refinement=delta,
            label_refinement=coord,
            fresh_refinement=fresh,
            noise=(
                row["precision_limited"]
                or row["beyond_noise"] > 0
                or row["eerd"] <= 0
                or max(delta, row["cost_per_eps4"]) > max(1e-6, abs(coef) * 0.02)
                or max(coord, fresh) > 0.1
                or max(
                    row["endpoint"], row["normal_error"], row["fresh_endpoint"], row["fresh_step"]
                )
                > 1e-3 * e**2
                or (shared and (ctx.get("near_zero", True) or not ctx["derivatives_ok"]))
            ),
        )
    return row


def _orbital(out, key, pilot, panel, calls):
    from .methods import Window, model

    selection = read_json(Path(panel) / "selection.json")
    slot, j = int(key[1]), int(key[4])
    biased = key.endswith("biased")
    mean = np.array([0.5 if biased else 0.0, 0.0])
    law = "biased" if biased else "centered"
    window = selection["windows"][slot]
    ctx = dict(
        study="pendulum",
        slot=slot,
        j=j,
        law=law,
        role=window["role"],
        anchor=window.get("anchor"),
        B=window.get("B"),
    )
    if not window["eligible"]:
        return [dict(ctx, available=False, reason=window["reason"], same_as=window.get("same_as"))]
    tau = selection["tau"]
    rho = window["rho_lin"]
    e = min(0.5 * tau, 0.2 * rho) * 2.0**-j / (1 + np.linalg.norm(mean))
    q, u = np.asarray(window["q"]), np.asarray(window["u"])
    envelope = selection["envelope"]
    ctx.update(
        eps=e,
        relative_half_tau=e / (0.5 * tau),
        rho_lin=rho,
        envelope=envelope,
        derivatives_ok=window["derivatives_ok"],
        **window.get(law, {}),
    )
    expert = tape(q[None], u[None], calls).psi[0]
    jobs = []
    records = []
    for fine in (False, True):
        opt = precision(e, fine)
        w = Window(model(), q, u[:, None], options=opt)
        try:
            ref = w.local_reference(e, mean=mean)
        except NUMERICAL as err:
            ref = dict(ok=False, reason=getattr(err, "reason", str(err)))
        for metric in ("model_calls", "derivative_calls"):
            calls[metric] += len(u) + ref.get(metric, 0)
        jobs.append((w, ref, fine))
        records.append(dict(fine=fine, options=asdict(opt), reference=ref))
    write_json(out / "references.json", records)
    prediction = None
    ref = jobs[-1][1]
    ctx.update(reference_ok=ref["ok"], reference_reason=ref["reason"])
    if ref["ok"]:
        d = np.asarray(ref["d"]).ravel()
        shift = (np.asarray(ref["actions"]).ravel() - u) / e
        ctx.update(
            first_order_error=inf(shift - d),
            repair_inf=ref["repair_inf"],
            repair_over_eps2=ref.get("repair_over_eps2"),
            buffer_inf=ref.get("buffer_inf", 0.0),
            residual_slack=ref.get("residual_slack"),
            shift_error=ref["endpoint_error"],
            shift_slack=3 - inf(ref["actions"]),
        )
        if "horizontal_deformation" in ctx and ctx["derivatives_ok"]:
            prediction = ctx["horizontal_deformation"] + float(d @ jobs[-1][0].blocks().G @ d)
    rows = []
    for n in _orders(pilot, j):
        X = directions(n, mean)
        x = q + e * X * SCALE
        for kind in _methods(biased):
            begin = perf_counter()
            direct = [
                _precision_run(w, kind, q, x, mean, r, e, fine, calls, envelope)
                for w, r, fine in jobs
            ]
            row = _measure(dict(ctx, n=n), *direct, kind, expert, prediction)
            name = f"{kind}-{n}"
            with atomic(out / "pairs" / f"{name}.npz") as tmp:
                arrays = dict(X=X, expert=expert)
                for prefix, (labels, pairs, _) in zip(("coarse_", ""), direct, strict=True):
                    arrays.update({prefix + "labels_" + k: v for k, v in labels.items()})
                    arrays.update({prefix + k: v for k, v in pairs.items()})
                np.savez_compressed(tmp, **arrays)
            with (
                atomic(out / "traces" / f"{name}.json.gz") as tmp,
                gzip.open(tmp, "wt", encoding="utf-8") as f,
            ):
                f.write(encode(dict(coarse=direct[0][-1], fine=direct[1][-1])))
            rows.append(
                dict(
                    row,
                    raw=f"pairs/{name}.npz",
                    trace=f"traces/{name}.json.gz",
                    seconds=perf_counter() - begin,
                )
            )
    return rows


def run(key, out, bank=None, data=None, pilot=False, panel=None):
    if key not in tasks(pilot, True):
        raise ValueError(f"Unknown precision task {key}")
    out = Path(out)
    begin = perf_counter()
    calls = defaultdict(int)
    if key == "fixture":
        rows = local_fixture.run_fixture(out, pilot)
    elif key == "panel":
        rows = _panel(out, bank, data, calls)
    else:
        rows = _orbital(out, key, pilot, panel, calls)
    write_csv(out / "scales.csv", rows)
    write_json(
        out / "scales.json",
        dict(
            schema=1,
            key=key,
            pilot=pilot,
            resource="CPU",
            calls=dict(calls),
            seconds=perf_counter() - begin,
            rows=rows,
        ),
    )


def _group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def slope_windows(rows):
    """Report contiguous windows only. No deletion of failed interior radii."""
    keys = ("study", "law", "slot", "method", "n")
    for group in _group(rows, keys).values():
        group.sort(key=lambda r: r["j"])
        for length in (2, 4):
            for i in range(len(group) - length + 1):
                window = group[i : i + length]
                status = "ok"
                if window[-1]["j"] - window[0]["j"] != length - 1:
                    status = "incomplete"
                elif not all(r["available"] for r in window):
                    status = "unavailable"
                elif any(r["noise"] or r["eerd"] <= 0 for r in window):
                    status = "noise"
                slope = None
                if status == "ok":
                    a = np.log([r["eps"] for r in window])
                    b = np.log([r["eerd"] for r in window])
                    slope = float(
                        (a - a.mean()) @ (b - b.mean()) / ((a - a.mean()) @ (a - a.mean()))
                    )
                yield dict(
                    **{k: group[0][k] for k in keys},
                    first=window[0]["j"],
                    last=window[-1]["j"],
                    slope=slope,
                    status=status,
                )


def _refinement(rows):
    keys = ("study", "law", "slot", "method", "j")
    for group in _group(rows, keys).values():
        if len(group) != 2:
            continue
        a, b = sorted(group, key=lambda r: r["n"])
        ok = a["available"] and b["available"]
        diff = abs(a["coefficient"] - b["coefficient"]) if ok else None
        yield dict(
            **{k: a[k] for k in keys},
            n=a["n"],
            doubled=b["n"],
            available=ok,
            coefficient_change=diff,
            deformation_change=abs(a["deformation"] - b["deformation"]) if ok else None,
            noise=a["noise"] or b["noise"],
        )


def _repairs(rows):
    """One row per shared reference. Exclude the inward buffer from the repair norm."""
    for group in _group(
        [r for r in rows if r["study"] == "pendulum" and r["method"] == "shared"], ("slot", "law")
    ).values():
        # A doubled integration rule always uses the same reference.
        unique = {r["j"]: r for r in group}
        for j, r in sorted(unique.items()):
            previous = unique.get(j - 1)
            rate = None
            state = "unavailable"
            if r["reference_ok"]:
                state = "interior" if r["buffer_inf"] == 0 else "no_adjacent_scale"
                if r["buffer_inf"] > 0 and previous and previous["reference_ok"]:
                    if min(previous["repair_inf"], r["repair_inf"]) <= 1e-12:
                        state = "roundoff"
                    else:
                        rate = log(previous["repair_inf"] / r["repair_inf"]) / log(
                            previous["eps"] / r["eps"]
                        )
                        state = "observed"
            yield dict(
                **{
                    k: r.get(k)
                    for k in (
                        "task",
                        "slot",
                        "law",
                        "j",
                        "B",
                        "eps",
                        "reference_ok",
                        "reference_reason",
                        "buffer_inf",
                        "first_order_error",
                        "repair_inf",
                        "repair_over_eps2",
                        "shift_error",
                        "residual_slack",
                        "shift_slack",
                        "path_slack",
                        "fresh_slack",
                    )
                },
                order=rate,
                order_status=state,
            )


_NAMES = {
    "cleared": "Cleared",
    "uncleared": "Original",
    "larger": "Larger",
    "positive": "Positive",
    "zero_pair": "Paired",
    "one_sided": "One-sided",
    "qp": "Finite QP",
    "witness": "Witness",
    "shared": "Shift",
    "constrained": "Constrained",
    "direct": "Direct",
    "lift": "Original",
    "waypoint": "Mean",
}


def _sheet(rows, out, stem, fixture):
    from matplotlib import pyplot as plt

    from rechunk.figure_style import DOUBLE, save_figure

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.95))
    palette = ["#1766a3", "#b44018", "#158165", "#8b3c70", "#38454c"]
    xticks = sorted({r["j"] for r in rows})
    groups = _group(rows, ("method",))
    for k, ((method,), group) in enumerate(groups.items()):
        group.sort(key=lambda r: r["j"])
        points = {r["j"]: r for r in group}
        color = palette[k]
        for ax, field, target in zip(
            axes, ("coefficient", "deformation"), ("target", "deformation_target"), strict=True
        ):
            xx = np.arange(min(xticks), max(xticks) + 1)
            ys = np.array([points.get(j, {}).get(field) for j in xx], dtype=float)
            noise = np.array([points.get(j, {}).get("noise", True) for j in xx]) & np.isfinite(ys)
            ok = np.isfinite(ys) & ~noise
            # Every noisy observation remains visible as a cross. Missing
            # assignments have no plotted value, with counts in the side table.
            ax.plot(
                xx,
                np.where(ok, ys, np.nan),
                color=color,
                marker="os^Dv"[k],
                label=_NAMES[method],
                linestyle="-" if k % 2 == 0 else "--",
                markersize=4,
            )
            ax.scatter(xx[noise], ys[noise], color=color, marker="x", s=13)
            theory = next((r.get(target) for r in group if r.get(target) is not None), None)
            if theory is not None:
                ax.axhline(theory, color=color, ls=":", lw=1.35)
    xlabel = r"$-\log_2\epsilon$" if fixture else r"$j$"
    for ax, ylabel in zip(
        axes,
        (r"EERD $/\epsilon^p$" if fixture else r"EERD $/\epsilon^4$", r"Deformation $/\epsilon^2$"),
        strict=True,
    ):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_xticks(xticks[:: max(1, (len(xticks) + 5) // 6)])
        if not fixture:
            ax.set_yscale("symlog", linthresh=1e-8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(4, len(names)))
    fig.subplots_adjust(left=0.125, right=0.975, bottom=0.2, top=0.75, wspace=0.48)
    save_figure(fig, out, stem)
    plt.close(fig)


def report(paths, out, paper=False, figures=True):
    """No simulation, optimization or coefficients are computed here."""
    from rechunk.io import write_text

    out = Path(out)
    rows = []
    panel = []
    missing = []
    costs = []
    for path in sorted(map(Path, paths)):
        job = read_json(path / "scales.json")
        costs.append(dict(key=job["key"], seconds=job["seconds"], **job["calls"]))
        for r in job["rows"]:
            if r["study"] == "panel":
                panel.append(r)
            elif "n" not in r or "j" not in r:
                missing.append(dict(r, task=job["key"]))
            else:
                rows.append(dict(r, task=job["key"], slot=r.get("slot")))
    write_csv(out / "scaling.csv", rows)
    write_csv(out / "scaling-slopes.csv", slope_windows(rows))
    write_csv(out / "scaling-refinement.csv", _refinement(rows))
    write_csv(out / "scaling-repair.csv", _repairs(rows))
    write_csv(out / "scaling-costs.csv", costs)
    write_csv(out / "scaling-unavailable.csv", missing)
    write_csv(out / "scaling-panel.csv", panel)
    summary = [
        "# Local precision diagnostics",
        "",
        f"Verified jobs {len(costs)}. Measured complete laws {sum(r['available'] for r in rows)} "
        f"of {len(rows)} attempted cells. Additional unavailable jobs {len(missing)}.",
        f"Complete cells with precision flags {sum(r['available'] and r['noise'] for r in rows)}.",
        "",
        "Read `scaling-panel.csv` and `scaling-unavailable.csv` before pooling any rows. "
        "Only complete positive windows above the noise floor receive slopes. "
        "Dotted lines are independent predictions. Crosses mark precision flags. "
        "Blank regions indicate unavailable observations. Fixture p = 4 except for the "
        "one-sided assignment, where p = 2. File names include the law and order. "
        "The panel is diagnostic. Each row refers to a window, never a recovery rate.",
        "",
        "Open the raw arrays under `scaling/<task>/<raw>`. "
        "See docs/pendulum_scaling.md for precision criteria and field definitions.",
    ]
    write_text(out / "scaling.md", "\n".join(summary) + "\n")
    if figures and rows:
        from rechunk.figure_style import export_mode, paper_style

        with export_mode(paper), paper_style():
            for (study, law, slot, n), group in _group(rows, ("study", "law", "slot", "n")).items():
                if not any(r["available"] for r in group):
                    continue
                fixture = study == "fixture"
                stem = ("E1" if fixture else f"E3-w{slot}") + f"-{law}-n{n}"
                _sheet(group, out, stem, fixture)
