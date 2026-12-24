#!/bin/bash
# Local PyTorch accelerator task. Keep the dispatch compatible with sealref's guards.
set -euo pipefail
TASK="${1:-help}"
shift || true
TASK_TIMEOUT="${TASK_TIMEOUT:-1800}"
export LB_CLOCK_STATE="unlocked"
run_with_timeout() {
    # The sealed card's cmd dispatch runs its blackbox guard before calling us.
    if [[ "$TASK" == cmd && "${1:-}" == bash && "${3:-}" == "python3 notes/"* ]]; then
        set -- python3 "${3#python3 }"
    fi
    if [[ "$1" == python3 ]]; then
        shift
        local -a guard=()
        if [[ -n "${FK_MON_PROFILE:-}" ]]; then
            guard=(timeout --signal=KILL "$TASK_TIMEOUT")
        fi
        "${guard[@]}" "$FK_HW_PYTHON" -I "$FK_HW_BRIDGE" "$FK_HW_REQUEST" "$FK_HW_OUTPUT" "$@"
    else
        timeout --signal=KILL "$TASK_TIMEOUT" "$@"
    fi
}

case "$TASK" in
    correctness) run_with_timeout python3 eval/bench.py --mode correctness ;;
    profile)     run_with_timeout python3 eval/bench.py --mode profile ;;
    perf|all)    run_with_timeout python3 eval/bench.py --mode all ;;
    cardref)     run_with_timeout python3 eval/bench.py --mode all --impl ref ;;
    ref)         run_with_timeout python3 eval/bench.py --mode ref ;;
    calibrate)   run_with_timeout python3 eval/bench.py --mode calibrate ;;
    cmd)         run_with_timeout bash -c "$*" ;;
    *)           echo "Unsupported task $TASK" >&2; exit 2 ;;
esac
echo "[gpu_entry.sh] task=$TASK finished"
