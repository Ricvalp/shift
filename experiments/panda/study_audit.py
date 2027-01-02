"""Audit replay and command sensitivities before admitting a reference to the study."""

import numpy as np
from scipy.spatial.transform import Rotation

from rechunk.io import seed, write_csv, write_json

ETAS = (1e-3, 1e-4, 1e-5, 1e-6)


def discrepancy(dyn, predicted, actual):
    if predicted.shape != actual.shape or predicted.ndim != 2 or predicted.shape[1] != 53:
        raise ValueError("Expected matched Panda state trajectories")
    if not (np.isfinite(predicted).all() and np.isfinite(actual).all()):
        raise FloatingPointError("Nonfinite state in replay comparison")
    # Both local charts have the same fixed origin. It cancels in the
    # relative rotation, giving the shortest angular distance on SO(3).
    rot = Rotation.from_rotvec(predicted[:, 12:15]).inv() * Rotation.from_rotvec(actual[:, 12:15])
    scaled = dyn.residual(predicted, actual)
    return dict(
        cube_m=np.linalg.norm(predicted[:, 9:12] - actual[:, 9:12], axis=1).max(),
        orientation_rad=rot.magnitude().max(),
        arm_rad=np.abs(predicted[:, :7] - actual[:, :7]).max(),
        finger_m=np.abs(predicted[:, 7:9] - actual[:, 7:9]).max(),
        servo=np.abs(predicted[:, 30:38] - actual[:, 30:38]).max(),
        scaled_velocity=np.abs(scaled[:, 15:30]).max(),
        scaled_warmstart=np.abs(scaled[:, 38:]).max(),
    )


def _native_replay(m, ref, dyn):
    """Check policy replay against the archive and observe every native solver substep."""
    from . import panda, study_policy
    from .study_data import native

    d = native(m, ref, 0)
    # A separate copy lets the actual policy transition run unmodified. At
    # each command we independently advance the same setpoint one substep at
    # a time. mj_step leaves the contacts from *before* integration available.
    sub = native(m, ref, 0)
    cube = m.geom("box").id
    pads = [m.geom(side + "_finger_pad").id for side in ("left", "right")]
    contacts = np.empty((len(ref["u"]), 4, 2), dtype=bool)
    archive_error = dict.fromkeys(panda.STATE_FIELDS, 0.0)
    substep_error = dict.fromkeys(panda.STATE_FIELDS, 0.0)
    actual = [dyn.encode(d)]
    for i, cmd in enumerate(ref["u"]):
        study_policy.native_step(m, d, cmd)
        sub.ctrl[:] = d.ctrl
        for j in range(4):
            panda.mj.mj_step(m, sub)
            # Match the geometric MJX contact test. The policy evaluation's
            # positive normal force test is a separate grasp measurement.
            c = sub.contact
            pairs = c.geom[c.dist < c.includemargin]
            touches = pairs[(pairs == cube).any(axis=1)]
            contacts[i, j] = [pad in touches for pad in pads]
        panda.mj.mj_forward(m, sub)
        if np.any(sub.warning.number):
            raise FloatingPointError(f"Native contact replay warning {sub.warning.number}")
        for k in panda.STATE_FIELDS:
            v = getattr(d, k)
            diff = np.abs(v - ref[k][i + 1]).max()
            sub_diff = np.abs(v - getattr(sub, k)).max()
            if not np.isfinite([diff, sub_diff]).all():
                raise FloatingPointError(f"Nonfinite native replay at command {i}, field {k}")
            archive_error[k] = max(archive_error[k], diff)
            substep_error[k] = max(substep_error[k], sub_diff)
        actual.append(dyn.encode(d))
    return np.asarray(actual), contacts, archive_error, substep_error


def _contact_stats(native, mjx):
    if native.shape != mjx.shape or native.shape[1:] != (4, 2):
        raise ValueError("Expected matched (commands, 4 substeps, 2 fingers) contact sequences")
    changed = native != mjx
    # Count substeps once even when both fingers disagree.
    mismatch = changed.any(axis=-1)
    return dict(
        substeps=mismatch.size,
        native_contact_substeps=int(native.any(axis=-1).sum()),
        native_bilateral_substeps=int(native.all(axis=-1).sum()),
        mjx_contact_substeps=int(mjx.any(axis=-1).sum()),
        mjx_bilateral_substeps=int(mjx.all(axis=-1).sum()),
        left_mismatch_substeps=int(changed[..., 0].sum()),
        right_mismatch_substeps=int(changed[..., 1].sum()),
        contact_mismatch_substeps=int(mismatch.sum()),
        contact_mismatch_fraction=float(mismatch.mean()),
    )


def _inside_gripper(dyn, x, u):
    """Separate the finger derivative from the kink at an exact servo stop.

    On a diagnostic copy, keep absolute finger setpoints 0.2 mm inside
    either limit. This exceeds .04 * sqrt(8) * max(ETAS), even if all the
    direction's energy goes into same-sign finger perturbations.
    """
    cmd = u.copy()
    start = x[37]
    lo, hi = dyn.bounds[7]
    targets = np.clip(start + 0.04 * np.cumsum(u[:, 7]), lo + 0.0002, hi - 0.0002)
    cmd[:, 7] = np.diff(np.r_[start, targets]) / 0.04
    if np.max(np.abs(cmd)) > 1:
        raise ValueError("Invalid gripper probe")
    return cmd


def checks(dyn, phase, t, x, u, opts, *, cases=("arm", "all")):
    """Check the scaled endpoint Jacobian before any metric whitening by a solver."""
    _, jac, _ = dyn.linearize(x, u)
    J = jac[-1] / dyn.scale[:, None]
    sv = np.linalg.svd(J, compute_uv=False)
    threshold = sv[0] * opts["rank_rtol"]
    contacts = dyn.contacts(x, u)
    saturation = dyn.saturation(x, u)
    rank = int((sv > threshold).sum())
    summary = dict(
        phase=phase,
        t=t,
        horizon=len(u),
        rank=rank,
        nullity=J.shape[1] - rank,
        threshold=threshold,
        singular_values=sv,
        substeps_in_contact=int(contacts.any(axis=-1).sum()),
        bilateral_substeps=int(contacts.all(axis=-1).sum()),
        active_controls=int((saturation != 0).any(axis=1).sum()),
        command_bounds=int(np.count_nonzero(saturation[:, 0])),
        servo_bounds=int(np.count_nonzero(saturation[:, 1])),
    )
    rows = []
    for case in cases:
        rng = np.random.default_rng(seed("panda-fd", t, len(u), case))
        direction = rng.normal(size=u.shape)
        if case == "arm":
            direction[:, 7] = 0.0
        direction /= np.linalg.norm(direction)
        ad = J @ direction.ravel()
        for eta in ETAS:
            up, um = u + eta * direction, u - eta * direction
            p, cp = dyn.trace(x, up)
            m, cm = dyn.trace(x, um)
            fd = dyn.residual(p[-1], m[-1]) / (2 * eta)
            error = np.linalg.norm(fd - ad)
            ad_norm, fd_norm = np.linalg.norm(ad), np.linalg.norm(fd)
            if not np.isfinite([error, ad_norm, fd_norm]).all():
                raise FloatingPointError(
                    f"Nonfinite derivative comparison in {phase}, {case}, {eta}"
                )
            rows.append(
                dict(
                    phase=phase,
                    t=t,
                    horizon=len(u),
                    case=case,
                    eta=eta,
                    ad_norm=ad_norm,
                    fd_norm=fd_norm,
                    abs_error=error,
                    rel_error=error / max(1e-12, ad_norm, fd_norm),
                    contact_switch=bool(np.any(cp != contacts) or np.any(cm != contacts)),
                    clipping_switch=bool(
                        np.any(dyn.saturation(x, up) != saturation)
                        or np.any(dyn.saturation(x, um) != saturation)
                    ),
                )
            )
    return summary, rows


def _replay_passes(row):
    entire = row["phase"] == "entire"
    return bool(
        row["cube_m"] <= (0.01 if entire else 0.004)
        and row["orientation_rad"] <= (0.15 if entire else 0.10)
        and row["arm_rad"] <= 0.02
        and row["finger_m"] <= 0.004
        and row["servo"] < 1e-10
    )


def _direction_stats(group):
    # The arm-only direction is the smooth test. Locked gripper controls
    # produce clipping ties. Keep all directions and every eta in the audit.
    smooth = [
        r
        for r in group
        if r["case"] == "arm" and not r["contact_switch"] and not r["clipping_switch"]
    ]
    passing = {r["eta"] for r in smooth if r["rel_error"] < 0.01 and r["ad_norm"] > 1e-8}
    return dict(
        passed=len(passing) >= 2,
        smooth_samples=len(smooth),
        passing_step_sizes=len(passing),
        contact_switches=sum(r["contact_switch"] for r in group),
        clipping_switches=sum(r["clipping_switch"] for r in group),
        max_relative_error=max(r["rel_error"] for r in group),
        max_smooth_relative_error=max((r["rel_error"] for r in smooth), default=None),
    )


def _contact_gates(ranks, block):
    # Identify the intended phase and horizon explicitly, irrespective of
    # the iteration order of a configuration loaded from JSON.
    summary = {r["phase"]: r for r in ranks if r["horizon"] == block}
    return dict(
        free_approach=summary["approach"]["substeps_in_contact"] == 0,
        closure_contact=summary["closure"]["bilateral_substeps"] > 0,
        sustained_grasp=summary["lift"]["bilateral_substeps"] == 4 * block,
    )


def _finish(result, out, log):
    gates = result["gates"]
    failures = [name for name, ok in gates.items() if not ok]
    passed = bool(gates) and not failures
    result.update(passed=passed, failed_gates=failures)
    write_json(out / "audit.json", result)
    if passed:
        print(f"Panda audit PASSED ({len(gates)} checks)", flush=True)
    else:
        print(
            f"Panda audit FAILED. Training blocked by {', '.join(failures)}. "
            f"Inspect {out / 'audit.json'}",
            flush=True,
        )
    log.metrics("audit", dict(passed=passed, failure_count=len(failures)))
    log.metrics("gate", gates)
    if result["replay"]:
        log.metrics("replay", dict(passed=passed, **result["replay"][0]))


def audit(m, ref, dyn, cfg, out, log):
    from . import study_policy as policy
    from .study_data import B, K
    from .study_protocol import EVAL, TRAIN

    gates, replay, ranks, rows = {}, [], [], []
    interior = []
    result = dict(gates=gates, replay=replay, ranks=ranks, directions=rows, interior=interior)
    try:
        actual, native_contacts, recording, substeps = _native_replay(m, ref, dyn)
        result.update(native_archive_error=recording, native_substep_error=substeps)
        gates["native_recording"] = bool(max(recording.values()) <= 1e-10)
        gates["native_substeps"] = bool(max(substeps.values()) <= 1e-10)
        full, contacts = dyn.trace(actual[0], ref["u"])
        np.savez_compressed(
            out / "replay.npz",
            native=actual,
            mjx=full,
            contacts=contacts,
            native_contacts=native_contacts,
            scale=dyn.scale,
            action=ref["u"],
            target=ref["target"],
        )
        replay.append(
            dict(
                t=0,
                phase="entire",
                **discrepancy(dyn, full, actual),
                **_contact_stats(native_contacts, contacts),
            )
        )
        for tag, states in [("native", actual), ("mjx", full)]:
            distance = np.linalg.norm(states[-policy.HOLD_FRAMES :, 9:12] - ref["target"], axis=1)
            gates[f"{tag}_hold"] = bool(distance.max() <= policy.HOLD_RADIUS)

        for phase, t in EVAL.items():
            for start in [t, *TRAIN[phase]]:
                window = slice(start, start + K + B)
                path, mask = dyn.trace(actual[start], ref["u"][window])
                replay.append(
                    dict(
                        t=start,
                        phase=phase,
                        **discrepancy(dyn, path, actual[start : start + K + B + 1]),
                        **_contact_stats(native_contacts[window], mask),
                    )
                )
                if start == t:
                    for h in [1, B]:
                        rank, errors = checks(
                            dyn,
                            phase,
                            t,
                            path[K],
                            ref["u"][t + K : t + K + h],
                            cfg["teacher"]["solver"],
                        )
                        stats = _direction_stats(errors)
                        key = f"{phase}_{h}"
                        gates[key] = stats["passed"]
                        ranks.append(dict(rank, command_t=t + K, **stats))
                        rows.extend(dict(r, command_t=t + K) for r in errors)
                        log.metrics(key, dict(rank=rank["rank"], **stats))
                        # Repeat the very same eight-channel direction off the
                        # stop. Preserve the on-reference values and gate.
                        probe = _inside_gripper(dyn, path[K], ref["u"][t + K : t + K + h])
                        _, extra = checks(
                            dyn, phase, t, path[K], probe, cfg["teacher"]["solver"], cases=("all",)
                        )
                        interior.extend(dict(r, command_t=t + K) for r in extra)
                        log.metrics(
                            f"interior/{key}",
                            dict(
                                max_relative_error=max(r["rel_error"] for r in extra),
                                contact_switches=sum(r["contact_switch"] for r in extra),
                                clipping_switches=sum(r["clipping_switch"] for r in extra),
                            ),
                        )
        gates.update(_contact_gates(ranks, B))
    except (FloatingPointError, np.linalg.LinAlgError) as err:
        # Keep a diagnostic artifact on numerical rejection. A programming
        # error or missing dependency should still fail the scheduler task.
        gates["numerics"] = False
        result["numerical_error"] = f"{type(err).__name__}: {err}"
        print(f"Panda audit encountered {result['numerical_error']}", flush=True)

    for row in replay:
        gates[f"replay_{row['t']}"] = _replay_passes(row)
    write_csv(out / "directions.csv", rows)
    write_csv(out / "interior.csv", interior)
    write_csv(out / "rank.csv", ranks)
    write_csv(out / "replay.csv", replay)
    _finish(result, out, log)
