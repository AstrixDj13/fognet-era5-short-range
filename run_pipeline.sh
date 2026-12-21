#!/bin/bash
# Full pipeline for one run: ERA5 and METAR data preparation, FogNet training for every
# fog label window and lead time (one model per seed), reference forecasts, bootstrap
# intervals and summaries. All outputs go to runs/Run_<timestamp><tag>/.
#
#   bash run_pipeline.sh                              # leads 0, 6, 12, 24 h; windows 0 and 3 h
#   LEADS=3 FOG_WINDOWS=0 RUN_TAG=_lead3 bash run_pipeline.sh
set -e

# --- Configuration ---
START_YEAR=2011
END_YEAR=2022
TRAIN_YEARS="2011,2012,2013,2014,2015,2016,2017,2019,2021"
VAL_YEARS="2018,2020"
TEST_YEARS="2022"

TARGET_MODE="C"
STATIONS="EICK,EIKN"
# Inputs at t are labelled with fog at t + lead (0 = diagnosis at the input time). Leads off
# the 6-hourly input times (e.g. 3 h) are verified at 03/09/15/21 UTC; persistence then needs
# the 0 h exact-time labels, so run the default leads first.
LEADS="${LEADS:-0 6 12 24}"
# Fog label window in hours: 0 = fog reported within +/-30 min of the label time,
# 3 = fog reported at any time within +/-3 h. The input cubes are shared by both.
FOG_WINDOWS="${FOG_WINDOWS:-0 3}"
MONTHS="all"
# Fields at t-12 h and t-6 h are stacked with those at t
HISTORY_HOURS="6,12"
BATCH_SIZE=32
EPOCHS=50
LEARNING_RATE=0.0009
WEIGHT_PENALTY=0.001
DROPOUT=0.4
SEEDS="${SEEDS:-1 2 3}"
# Training variants used for the robustness check:
#   SELECT_BY      val_loss (default), val_hss (epoch kept and early stopping by validation HSS)
#                  or last (no early stopping, final epoch kept)
#   CLASS_WEIGHTS  0 (default) or 1 (inverse-frequency weighted cross-entropy)
#   BENCHMARK_RUN  run folder to compare against at the end, e.g. runs/Run_<timestamp>
SELECT_BY="${SELECT_BY:-val_loss}"
CLASS_WEIGHTS="${CLASS_WEIGHTS:-0}"
VARIANT_TAG=""
[ "$SELECT_BY" != "val_loss" ] && VARIANT_TAG="${VARIANT_TAG}_${SELECT_BY#val_}"
[ "$CLASS_WEIGHTS" = "1" ] && VARIANT_TAG="${VARIANT_TAG}_cw"
VARIANT_TAG="${VARIANT_TAG}${RUN_TAG:-}"
BENCHMARK_RUN="${BENCHMARK_RUN:-}"
VARIANT_ARGS="--select_by $SELECT_BY"
[ "$CLASS_WEIGHTS" = "1" ] && VARIANT_ARGS="$VARIANT_ARGS --class_weights"

# --- Run folder ---
RUN_ID="Run_$(date +%Y%m%d_%H%M%S)${VARIANT_TAG}"
RUN_DIR="./runs/${RUN_ID}"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

{
    echo "run_id:          $RUN_ID"
    echo "started:         $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "git_commit:      $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "years:           $START_YEAR-$END_YEAR"
    echo "train_years:     $TRAIN_YEARS"
    echo "val_years:       $VAL_YEARS"
    echo "test_years:      $TEST_YEARS"
    echo "target_mode:     $TARGET_MODE"
    echo "stations:        $STATIONS"
    echo "leads:           $LEADS"
    echo "fog_windows:     $FOG_WINDOWS"
    echo "history_hours:   $HISTORY_HOURS"
    echo "months:          $MONTHS"
    echo "batch_size:      $BATCH_SIZE"
    echo "epochs:          $EPOCHS"
    echo "learning_rate:   $LEARNING_RATE"
    echo "weight_penalty:  $WEIGHT_PENALTY"
    echo "dropout:         $DROPOUT"
    echo "seeds:           $SEEDS"
    echo "select_by:       $SELECT_BY"
    echo "class_weights:   $CLASS_WEIGHTS"
} > "$RUN_DIR/run_config.txt"

echo "Run folder: $RUN_DIR"
echo "Stations: $STATIONS   Leads: $LEADS h   Fog windows: $FOG_WINDOWS h   Seeds: $SEEDS"

# Label folder suffix of a fog window (as in prepare_base_case_data.py)
label_tag() { if [ "$1" = "0" ]; then echo ""; else echo "_W$1"; fi; }

# 1. Data: input cubes once per station-year, labels per lead and window.
#    Label files are written last, so a station-year with all its labels is complete.
for W in $FOG_WINDOWS; do
    TAG=$(label_tag $W)
    DATA_MISSING=0
    for YEAR in $(seq $START_YEAR $END_YEAR); do
        for ST in ${STATIONS//,/ }; do
            for LEAD in $LEADS; do
                [ -f "./data/${LEAD}HOURS${TAG}/TARGET/target${YEAR}_${ST}_${LEAD}.csv" ] || DATA_MISSING=1
            done
        done
    done
    if [ $DATA_MISSING -eq 0 ]; then
        echo "[1] Fog window $W h: data complete"
    else
        echo "[1] Fog window $W h: preparing missing station-years"
        python prepare_base_case_data.py \
            --start_year $START_YEAR --end_year $END_YEAR \
            --stations "$STATIONS" \
            --lead_hours "${LEADS// /,}" \
            --target_mode $TARGET_MODE \
            --fog_window_hours $W \
            --months "$MONTHS" \
            --history_hours "$HISTORY_HOURS"
    fi
done

# Use the first GPU (or MIG instance) if there is one
MIG_UUID=$(nvidia-smi -L 2>/dev/null | grep -oP 'MIG-[a-f0-9-]+' | head -1)
if [ -n "$MIG_UUID" ]; then
    export CUDA_VISIBLE_DEVICES="$MIG_UUID"
elif nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    export CUDA_VISIBLE_DEVICES=0
else
    echo "No GPU found; training on the CPU"
fi

# 2. Training and evaluation per window, lead time and seed
for W in $FOG_WINDOWS; do
    TAG=$(label_tag $W)
    for LEAD in $LEADS; do
        LEAD_DIR="$RUN_DIR/lead_${LEAD}h_w${W}"
        SEED_DIRS=""
        for SEED in $SEEDS; do
            echo "[2] Window $W h, lead $LEAD h, seed $SEED"
            python src/train.py \
                --name "BaseCase_S3" \
                --directory "./data/" \
                --output_directory "$LEAD_DIR/seed_${SEED}" \
                --time_horizon $LEAD \
                --label_tag "$TAG" \
                --stations "$STATIONS" \
                --train_years "$TRAIN_YEARS" \
                --val_years "$VAL_YEARS" \
                --test_years "$TEST_YEARS" \
                --batch_size $BATCH_SIZE \
                --epochs $EPOCHS \
                --learning_rate $LEARNING_RATE \
                --weight_penalty $WEIGHT_PENALTY \
                --dropout $DROPOUT \
                --seed $SEED \
                $VARIANT_ARGS \
                --force
            SEED_DIRS="$SEED_DIRS $LEAD_DIR/seed_${SEED}"
        done

        # 3. Seed summary, reference forecasts and bootstrap intervals
        echo "[3] Window $W h, lead $LEAD h: summary, references, bootstrap"
        python summarize_runs.py --runs $SEED_DIRS --out "$LEAD_DIR/seed_summary.csv"
        python reference_baselines.py \
            --data_dir "./data" \
            --lead_hours $LEAD \
            --label_tag "$TAG" \
            --stations "$STATIONS" \
            --train_years "$TRAIN_YEARS" \
            --val_years "$VAL_YEARS" \
            --test_years "$TEST_YEARS" \
            --out "$LEAD_DIR/reference_baselines.csv"
        python bootstrap_ci.py --lead_dir "$LEAD_DIR"
    done
done

# 4. Skill against lead time
python lead_summary.py --sweep_dir "$RUN_DIR"

# 5. Paired comparison with another run on the same samples, if given
if [ -n "$BENCHMARK_RUN" ]; then
    python compare_runs.py --benchmark "$BENCHMARK_RUN" --variant "$RUN_DIR"
fi

echo "finished:        $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$RUN_DIR/run_config.txt"
echo "Done. Outputs in $RUN_DIR"
