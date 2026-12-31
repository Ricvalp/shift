"""A. Fixed-input forecasts and sensitivities on the existing pendulum bank.

No optimizer runs here. In particular the corrected controls come exclusively
from the exact-dynamics archive, independently of any learned model's score.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from rechunk.geometry.linear import checked
from rechunk.io import write_csv, write_json, write_text
from rechunk.recovery import pendulum
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.transport import dynamics, sensitivities

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
B = HORIZONS[-1]
ZERO = 1e-12
GAP_RTOL = 1e-6


def _norm(x):
    return float(checked(np.linalg.norm(x)))


def _ratio(x, y):
    return x / y if y > ZERO else None


def _cos(x, y):
    a, b = _norm(x), _norm(y)
    if min(a, b) <= ZERO:
        return None
    return float(np.clip(np.vdot(x / a, y / b), -1.0, 1.0))


def _difference(name, actual, predicted, error=None):
    """Compare dimensionless vectors or matrices. Preserve undefined ratios."""
    a, p = _norm(actual), _norm(predicted)
    e = _norm(predicted - actual if error is None else error)
    return {
        f"{name}_true": a,
        f"{name}_wm": p,
        f"{name}_error": e,
        f"{name}_relative": _ratio(e, a),
        f"{name}_cos": _cos(actual, predicted),
    }


def _resolved(s, k):
    # A thin 2x1 SVD has a single mode. Wider matrices can also have a
    # right nullspace. Require separation both from zero and from neighbors.
    gap = max(ZERO, GAP_RTOL * s[0])
    return s[k] > gap and (len(s) == 1 or s[0] - s[1] > gap)


def _spectrum(actual, predicted):
    """Compare ordered modes up to sign and test WM gain on true input directions."""
    u, s, vt = np.linalg.svd(actual, full_matrices=False)
    p, t, wt = np.linalg.svd(predicted, full_matrices=False)
    row = {}
    for k, label in enumerate(("strong", "weak")):
        exists = k < len(s)
        reference = exists and _resolved(s, k)
        compare = reference and _resolved(t, k)
        row[label + "_true"] = float(s[k]) if exists else None
        row[label + "_wm"] = float(t[k]) if exists else None
        row[label + "_left_cos"] = abs(_cos(u[:, k], p[:, k])) if compare else None
        row[label + "_right_cos"] = abs(_cos(vt[k], wt[k])) if compare else None
        # The true right vector supplies *both* inputs. Signed alignment and
        # gain catch a reversal that sign-invariant SVD overlaps cannot see.
        row[label + "_effect_cos"] = None
        row[label + "_effect_gain"] = None
        if reference:
            v = predicted @ vt[k]
            row[label + "_effect_cos"] = _cos(u[:, k], v)
            row[label + "_effect_gain"] = _norm(v) / float(s[k])
    return row


@dataclass
class _Derivative:
    """All partials use scaled input/output states and torque divided by its limit."""

    state: np.ndarray
    action: np.ndarray
    chain: np.ndarray

    @classmethod
    def along(cls, dyn, x, u):
        a, b = dyn.jac(x[:-1], u)
        a = a * dyn.scale[None, :] / dyn.scale[:, None]
        b = b * dyn.limit / dyn.scale[:, None]
        return cls(a, b, sensitivities(a, b))

    def initial(self, h):
        return self.chain[h, :, :2]

    def controls(self, h):
        return self.chain[h, :, 2 : 2 + h]


@dataclass
class _Forecast:
    real: np.ndarray
    predicted: np.ndarray
    exact_jac: _Derivative
    wm_jac: _Derivative
    local_jac: _Derivative
    local_error: np.ndarray

    @classmethod
    def compute(cls, truth, model, x, u):
        real, predicted = truth.path(x, u), model.path(x, u)
        return cls(
            real,
            predicted,
            _Derivative.along(truth, real, u),
            _Derivative.along(model, predicted, u),
            _Derivative.along(model, real, u),
            truth.distance(model.step(real[:-1], u), real[1:]),
        )

    def measurements(self, h, truth, epsilon):
        a, p, local = self.exact_jac, self.wm_jac, self.local_jac
        residual = truth.residual(self.predicted[h], self.real[h])
        error = _norm(residual)
        row = dict(
            endpoint_error=error,
            error_over_epsilon=error / epsilon,
            theta_error=float(abs(residual[0]) * truth.scale[0]),
            theta_error_unwrapped=float(abs(self.predicted[h, 0] - self.real[h, 0])),
            omega_error=float(abs(self.predicted[h, 1] - self.real[h, 1])),
            one_step_rms=_norm(self.local_error[:h]) / float(np.sqrt(h)),
        )
        for name, actual, estimated in (
            ("state_jac", a.initial(h), p.initial(h)),
            ("action_jac", a.controls(h), p.controls(h)),
            ("local_state", a.state[:h], local.state[:h]),
            ("local_action", a.action[:h], local.action[:h]),
            ("forced_state_jac", a.initial(h), local.initial(h)),
            ("forced_action_jac", a.controls(h), local.controls(h)),
        ):
            row.update(_difference(name, actual, estimated))
        row.update(_spectrum(a.controls(h), p.controls(h)))
        return row


def _response(truth, base, changed, h, du=None):
    """Compare an actual start or action change and the linear prediction of it.

    Differentiate at the unchanged end of the intervention. A finite response
    lives on the cylinder, whereas Jacobian products live in the tangent space.
    """
    if du is None:
        delta = (changed.real[0] - base.real[0]) / truth.scale
        jac = _Derivative.initial
    else:
        delta = du[:h, 0] / truth.limit
        jac = _Derivative.controls
    real = truth.residual(changed.real[h], base.real[h])
    wm = truth.residual(changed.predicted[h], base.predicted[h])
    exact_linear = jac(base.exact_jac, h) @ delta
    wm_linear = jac(base.wm_jac, h) @ delta

    def residual(a, b):
        # The inputs here are already in nondimensional coordinates.
        return truth.residual(a * truth.scale, b * truth.scale)

    return dict(
        input_norm=_norm(delta),
        **_difference("directional", exact_linear, wm_linear),
        **_difference("finite", real, wm, error=residual(wm, real)),
        true_nonlinearity=_norm(residual(exact_linear, real)),
        wm_nonlinearity=_norm(residual(wm_linear, wm)),
        **{
            f"{name}_{axis}": float(value)
            for name, vector in (
                ("finite_true", real),
                ("finite_wm", wm),
                ("directional_true", exact_linear),
                ("directional_wm", wm_linear),
            )
            for axis, value in zip(("theta", "omega"), vector, strict=True)
        },
    )


def _inputs(start, data, corrections):
    i, t = start["episode"], start["time"]
    return (
        data["x"][i, t : t + B + 1],
        data["u"][i, t : t + B],
        np.asarray(start["query"], dtype=np.float64),
        corrections.get(start["start"]),
    )


def _recognition(truth, bank, recorded, replay, unchanged, result):
    """Would this physically valid correction satisfy either model target?"""
    physical = float(truth.distance(result.real[B], recorded))
    if physical > bank["epsilon"] or abs(result.real[:, 1]).max() > bank["envelope"]:
        raise ValueError("The archived correction fails physical replay")
    speed = float(abs(result.predicted[:, 1]).max())
    row = dict(
        true_miss=physical,
        true_benefit=float(truth.distance(unchanged.real[B], recorded)) - physical,
        wm_peak_speed=speed,
    )
    for name, target in (("recorded", recorded), ("replay", replay)):
        miss = float(truth.distance(result.predicted[B], target))
        row[name + "_miss"] = miss
        row[name + "_benefit"] = float(truth.distance(unchanged.predicted[B], target)) - miss
        row["recognized_" + name] = bool(speed <= bank["envelope"] and miss <= bank["epsilon"])
    return row


def diagnose(start, data, model, bank, corrections):
    """Return one worker record. The clean forecast is shared at aggregation."""
    truth = dynamics(pendulum)
    if (
        model.angle != truth.angle
        or model.limit != truth.limit
        or not np.array_equal(model.scale, truth.scale)
    ):
        raise ValueError("Mismatched dynamics coordinates")
    demo, u, q, corrected = _inputs(start, data, corrections)
    if demo.shape != (B + 1, 2) or u.shape != (B, 1):
        raise ValueError("Incomplete expert window")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        expert = _Forecast.compute(truth, model, demo[0], u)
        # _demonstrate rounds torques to float32 before integration and
        # archives those applied values and the actual states as float64.
        if not np.allclose(expert.real, demo, rtol=0, atol=1e-10):
            raise ValueError("Expert actions do not replay the archived trajectory")
        unchanged = _Forecast.compute(truth, model, q, u)
        branches = {"expert": expert, "perturbed": unchanged}
        changes = {"perturbation": (expert, unchanged, None)}
        gates = None
        if corrected is not None:
            if corrected.shape != (B, 1) or abs(checked(corrected)).max() > truth.limit:
                raise ValueError("Invalid reference actions")
            result = _Forecast.compute(truth, model, q, corrected)
            branches["corrected"] = result
            changes["correction"] = (unchanged, result, corrected - u)
            gates = _recognition(truth, bank, demo[B], expert.predicted[B], unchanged, result)
        return dict(
            start=start["start"],
            gates=gates,
            forecasts=[
                dict(kind=name, horizon=h, **forecast.measurements(h, truth, bank["epsilon"]))
                for name, forecast in branches.items()
                for h in HORIZONS
            ],
            responses=[
                dict(kind=name, horizon=h, **_response(truth, base, changed, h, du))
                for name, (base, changed, du) in changes.items()
                for h in HORIZONS
            ],
        )


def _tables(rows, bank, corrections):
    """Deduplicate shared expert windows, retaining paired starts in both other arms."""
    starts = {s["start"]: s for s in bank["starts"]}
    if (
        len(starts) != len(bank["starts"])
        or len(starts) != len(rows)
        or starts.keys() != {r["start"] for r in rows}
    ):
        raise ValueError("Missing or repeated diagnostic start")
    anchors, forecasts, responses, gates = set(), [], [], []
    for row in sorted(rows, key=lambda r: r["start"]):
        i = row["start"]
        s = starts[i]
        has_label = i in corrections
        if has_label != (row["gates"] is not None):
            raise ValueError(f"Incorrect reference coverage at start {i}")
        common = {k: s[k] for k in ("anchor", "episode_id", "time")}
        meta = dict(common, start=i, radius=s["radius"], direction=s["direction"], paired=has_label)
        if has_label:
            gates.append(dict(meta, **row["gates"]))
        for field, names, records in (
            ("forecasts", ["expert", "perturbed", "corrected"], forecasts),
            ("responses", ["perturbation", "correction"], responses),
        ):
            expected = {
                (name, h) for name in names if has_label or name != names[-1] for h in HORIZONS
            }
            pairs = {(r["kind"], r["horizon"]) for r in row[field]}
            if len(pairs) != len(row[field]) or pairs != expected:
                raise ValueError(f"Missing, extra or duplicate {field} at start {i}")
            for r in row[field]:
                if r["kind"] == "expert":
                    if (s["anchor"], r["horizon"]) in anchors:
                        continue
                    anchors.add((s["anchor"], r["horizon"]))
                    records.append(dict(common, **r))
                else:
                    records.append(dict(meta, **r))
    return forecasts, responses, gates


def _aggregate(forecasts, responses):
    # Preserve the full perturbed cohort and a matched subset alongside each
    # other. A direct uncorrected vs corrected comparison should use the latter.
    skip = {
        "start",
        "radius",
        "direction",
        "anchor",
        "episode_id",
        "time",
        "kind",
        "horizon",
        "paired",
    }
    grouped = defaultdict(list)
    for r in forecasts + responses:
        grouped[r["kind"], r["horizon"]].append(r)
        if r["kind"] == "perturbed" and r["paired"]:
            grouped["perturbed_paired", r["horizon"]].append(r)
    for (kind, h), group in grouped.items():
        for metric in sorted(group[0].keys() - skip):
            values = [r[metric] for r in group if r[metric] is not None]
            yield dict(
                kind=kind,
                horizon=h,
                metric=metric,
                total=len(group),
                defined=len(values),
                mean=float(checked(np.mean(values))) if values else None,
                median=float(np.median(values)) if values else None,
                p95=float(np.quantile(values, 0.95)) if values else None,
            )


def _summary(aggregates, gates):
    final = {(r["kind"], r["metric"]): r for r in aggregates if r["horizon"] == B}

    def mean(kind, key):
        return final.get((kind, key), {}).get("mean")

    return dict(
        starts=final["perturbed", "endpoint_error"]["total"],
        anchors=final["expert", "endpoint_error"]["total"],
        corrected=len(gates),
        expert_error=mean("expert", "endpoint_error"),
        perturbed_error=mean("perturbed", "endpoint_error"),
        paired_perturbed_error=mean("perturbed_paired", "endpoint_error"),
        corrected_error=mean("corrected", "endpoint_error"),
        corrected_action_jac_relative=mean("corrected", "action_jac_relative"),
        corrected_state_jac_relative=mean("corrected", "state_jac_relative"),
        recognized_recorded=sum(int(r["recognized_recorded"]) for r in gates),
        recognized_replay=sum(int(r["recognized_replay"]) for r in gates),
        directional_relative=mean("correction", "directional_relative"),
        finite_relative=mean("correction", "finite_relative"),
    )


def _report(aggregates, summary, bank):
    lines = [
        "# A · Pendulum world-model diagnostics",
        "",
        f"Each forecast uses the same initial state and actions in the model and simulator. "
        f"The {summary['anchors']} clean windows come from the training episodes. "
        f"All {summary['starts']} perturbations use the archived expert controls. "
        "The paired rows restrict this last comparison to starts with a physically valid "
        "64-action correction from constrained PATCH under exact dynamics.",
        "",
        "## Model recognition of physically valid corrections",
        "",
    ]
    n = summary["corrected"]
    if n:
        lines.extend(
            [
                f"Of {n} corrections, **{summary['recognized_recorded']}** pass the model check "
                f"against the recorded endpoint and **{summary['recognized_replay']}** against "
                "the model's own expert replay. Both checks use endpoint tolerance "
                f"{bank['epsilon']:.6g} and a predicted peak speed of at most "
                f"{bank['envelope']:.6g} rad/s.",
                "These counts measure recognition on a positive set. They do not measure solver "
                "coverage or the frequency of false positives.",
            ]
        )
    else:
        lines.append("This subset contains no eligible archived correction.")
    lines.extend(
        [
            "",
            "## Selected errors at step 64",
            "",
            "All errors use the normalized pendulum coordinates. Jacobian and response "
            "errors in this table are relative to the exact norm. Use the paired rows "
            "when comparing corrected and unchanged inputs.",
            "",
            "| Input | Metric | Defined / total | Mean | Median | 95th percentile |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    metrics = {
        "endpoint_error",
        "action_jac_relative",
        "state_jac_relative",
        "forced_action_jac_relative",
        "directional_relative",
        "finite_relative",
    }
    for r in aggregates:
        if r["horizon"] == B and r["metric"] in metrics:
            values = " | ".join(
                "—" if r[k] is None else f"{r[k]:.4g}" for k in ("mean", "median", "p95")
            )
            lines.append(
                f"| {r['kind']} | {r['metric']} | {r['defined']} / {r['total']} | {values} |"
            )
    lines.extend(
        [
            "",
            "The forced Jacobian propagates local model derivatives evaluated on the exact "
            "path. The free Jacobian follows each system's own path. The correction response "
            "measures the effect of replacing the controls at a fixed perturbed start. "
            "The perturbation response changes the start while holding expert controls fixed.",
            "",
            "[Play the trajectories](motion.html) · [All metrics by step](summary.csv) · "
            "[Forecasts](diagnostics.csv) · [Effects](responses.csv) · [Recognition](recognition.csv)",
            "",
        ]
    )
    return "\n".join(lines)


def _movies(out, logger, bank, data, model, corrections):
    # Select by archived start ID within radius. Keep this choice identical
    # across models, irrespective of recognition and prediction quality.
    choices = {}
    starts = sorted(bank["starts"], key=lambda s: s["start"])
    for s in starts:
        if s["start"] in corrections:
            choices.setdefault(s["radius"], s)
    clips = []
    truth = dynamics(pendulum)

    def record(s, kind, x, u, **tracks):
        name = f"{kind}-s{s['start']}-h{B}"
        tracks.update(Predicted=model.path(x, u), Realized=truth.path(x, u))
        logger.movie(name, tracks, dt=pendulum.DT, comparison=("Predicted", "Realized"))
        clips.append(dict(name=name, start=s["start"], radius=s["radius"], kind=kind))

    first = next(iter(choices.values()), starts[0])
    demo, u, q, _ = _inputs(first, data, corrections)
    record(first, "expert", demo[0], u)
    record(first, "perturbed", q, u, Expert=demo)
    for s in choices.values():
        demo, u, q, corrected = _inputs(s, data, corrections)
        record(s, "corrected", q, corrected, Expert=demo, Unchanged=truth.path(q, u))
    write_json(out / "clips.json", clips)
    write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def save(rows, out, logger, bank, data, model, corrections):
    forecasts, responses, gates = _tables(rows, bank, corrections)
    aggregates = list(_aggregate(forecasts, responses))
    summary = _summary(aggregates, gates)
    write_csv(out / "diagnostics.csv", forecasts)
    write_csv(out / "responses.csv", responses)
    write_csv(out / "recognition.csv", gates)
    write_csv(out / "summary.csv", aggregates)
    write_text(out / "diagnostics.md", _report(aggregates, summary, bank))
    logger.metrics("diagnostics", summary)
    telemetry = defaultdict(dict)
    for r in aggregates:
        if r["metric"] in {
            "endpoint_error",
            "local_action_relative",
            "action_jac_relative",
            "state_jac_relative",
            "forced_action_jac_relative",
            "weak_right_cos",
            "directional_relative",
            "finite_relative",
        }:
            metrics = telemetry[r["kind"], r["horizon"]]
            metrics[r["metric"]] = r["mean"]
            metrics[r["metric"] + "_defined"] = r["defined"]
    for (kind, h), metrics in telemetry.items():
        logger.metrics(f"diagnostics/{kind}/h{h}", metrics)
    _movies(out, logger, bank, data, model, corrections)
    return summary
