#!/bin/bash
# =============================================================================
# ConDU Reproduction - Run All Experiments
#
# 5 experiments, 8 configs total:
#   1. MTIL          : condu_MTIL_FT, condu_MTIL_LoRA
#   2. Agnostic MTIL : condu_agnostic_MTIL_FT, condu_agnostic_MTIL_LoRA
#   3. Few-shot MTIL : condu_fewshot_MTIL_FT, condu_fewshot_MTIL_LoRA
#   4. Ablation      : condu_ablation_expert_proto_FT
#   5. Ablation      : condu_ablation_no_rescaler_FT
#
# Usage:
#   bash reproduce/condu/scripts/run_all_benchmarks.sh              # run all
#   bash reproduce/condu/scripts/run_all_benchmarks.sh --only MTIL_FT
#   bash reproduce/condu/scripts/run_all_benchmarks.sh --ft-only
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIBCONTINUAL_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
GEN_CONFIG_SCRIPT="${LIBCONTINUAL_ROOT}/reproduce/condu/scripts/gen_benchmark_configs.py"
RUN_TRAINER_SCRIPT="${LIBCONTINUAL_ROOT}/run_trainer.py"

cd "${LIBCONTINUAL_ROOT}"

FT_ONLY=false
ONLY=""
AUTO_SHUTDOWN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --ft-only) FT_ONLY=true; shift ;;
        --only) ONLY="$2"; shift 2 ;;
        --shutdown) AUTO_SHUTDOWN=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Step 1: generate all configs
echo "Generating experiment configs..."
"${PYTHON_BIN}" "${GEN_CONFIG_SCRIPT}"
echo ""

# Step 2: define experiment list
ALL_EXPERIMENTS=(
    "MTIL_FT"
    "MTIL_LoRA"
    "agnostic_MTIL_FT"
    "agnostic_MTIL_LoRA"
    "fewshot_MTIL_FT"
    "fewshot_MTIL_LoRA"
    "ablation_expert_proto_FT"
    "ablation_no_rescaler_FT"
)

# Step 3: run experiments
TOTAL=0
PASSED=0
FAILED=0

for exp in "${ALL_EXPERIMENTS[@]}"; do
    # Filter: --only
    if [ -n "$ONLY" ] && [ "$exp" != "$ONLY" ]; then
        continue
    fi

    # Filter: --ft-only skips LoRA experiments
    if [ "$FT_ONLY" = true ] && [[ "$exp" == *"LoRA"* ]]; then
        continue
    fi

    CONFIG="condu_${exp}"
    LOG_DIR="log/condu_${exp}"
    mkdir -p "$LOG_DIR"

    TOTAL=$((TOTAL + 1))
    echo "================================================================"
    echo "  [$TOTAL] Experiment: $exp"
    echo "  Config: config/${CONFIG}.yaml"
    echo "  Log:    ${LOG_DIR}/train.log"
    echo "================================================================"

    if "${PYTHON_BIN}" "${RUN_TRAINER_SCRIPT}" --config "$CONFIG" 2>&1 | tee "${LOG_DIR}/train.log"; then
        PASSED=$((PASSED + 1))
        echo "  [$exp] DONE"
    else
        FAILED=$((FAILED + 1))
        echo "  [$exp] FAILED (see ${LOG_DIR}/train.log)"
    fi
    echo ""
done

echo "================================================================"
echo "  Summary: $PASSED passed, $FAILED failed, $TOTAL total"
echo "================================================================"

# Step 4: auto shutdown (AutoDL) if --shutdown flag is set and all experiments passed
if [ "$AUTO_SHUTDOWN" = true ]; then
    if [ "$FAILED" -eq 0 ]; then
        echo "All experiments passed. Shutting down in 60 seconds... (Ctrl+C to cancel)"
        sleep 60
        shutdown
    else
        echo "WARNING: $FAILED experiment(s) failed. Skipping auto-shutdown."
    fi
fi
