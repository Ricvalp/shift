#!/usr/bin/env bash
# Explicit batches for Peano. No scheduler commands unless the verb is submit.
set -euo pipefail

usage() {
    echo 'Usage: bash hpc/peano/paths.sh plan|submit|status|verify pilot|pendulum|lengths|maneuvers|confirmation' >&2
    echo '       bash hpc/peano/paths.sh preview|lock confirmation' >&2
    exit 2
}

[[ $# == 2 ]] || usage
verb=$1
group=$2
lock=plans/paths-confirmation.json
case "$verb" in
    plan|submit|status|verify) ;;
    preview|lock)
        [[ "$group" == confirmation ]] || usage
        args=()
        if [[ "$verb" == lock ]]; then
            args=(--out "$lock")
        fi
        exec python -B -m experiments.peano.paths_lock "${args[@]}"
        ;;
    *) usage ;;
esac
: "${WANDB_PROJECT:=shift}"
export WANDB_PROJECT

launch_or_inspect() {
    local out=$1
    shift
    echo "== $out =="
    case "$verb" in
        plan) python -B -m experiments.peano plan "$@" --wandb online ;;
        submit)
            if [[ -e "$out" ]]; then
                echo "Existing directory skipped. Inspect with python -m experiments.peano status $out" >&2
                return
            fi
            python -B -m experiments.peano submit "$@" --wandb online --out "$out"
            ;;
        status) python -B -m experiments.peano status "$out" ;;
        verify) python -B -m experiments.peano status "$out" --verify ;;
    esac
}

push_plan() {
    local name=$1 h=$2 cap=$3
    launch_or_inspect "runs/peano/paths-$profile-$name-h$h" pushing \
        --profile "$profile" --maneuver "$name" --prediction "$h" \
        --cpu-workers 16 --gpu-workers 4 --max-parallel "$cap"
}

case "$group" in
    confirmation)
        out=runs/peano/paths-confirmation
        launch_or_inspect "$out" pushing --profile full --paths-lock "$lock" \
            --cpu-workers 16 --gpu-workers 4 --max-parallel 8
        if [[ "$verb" == verify ]]; then
            cat "$out/report/report.md"
        fi
        ;;
    pendulum)
        for bank in 3322 3323 3324 3325 3326; do
            launch_or_inspect "runs/peano/pendulum-d$bank" pendulum --profile full \
                --data-seed "$bank" --cpu-workers 16 --max-parallel 2 --wandb-per-dataset
        done
        if [[ "$verb" == verify ]]; then
            python -B -m experiments.peano.pendulum_combine runs/peano/pendulum-d{3322..3326}
        fi
        ;;
    pilot|lengths|maneuvers)
        profile=full
        cap=2
        if [[ "$group" == pilot ]]; then
            profile=pilot
            cap=1
        fi
        if [[ "$group" != maneuvers ]]; then
            # The passage plan also scores ordinary success on the same original push.
            push_plan original 16 "$cap"
            push_plan passage 32 "$cap"
        fi
        if [[ "$verb" == verify && "$group" != maneuvers ]]; then
            python -B -m experiments.peano.pushing_lengths \
                "runs/peano/paths-$profile-original-h16" "runs/peano/paths-$profile-passage-h32"
        fi
        if [[ "$group" != lengths ]]; then
            for name in s-curve switch double-rotation; do
                push_plan "$name" 32 "$cap"
            done
        fi
        ;;
    *) usage ;;
esac
