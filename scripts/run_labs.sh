#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
script="$PWD/scripts/run_labs.sh"
comparison_script="$PWD/scripts/compare_outputs.py"
evidence_dir="$PWD/evidence"
mkdir -p "$evidence_dir"
lab1_input="$PWD/inputs/brain_mr_input.jpg"
python_bin=${PYTHON:-python3}

logged() {
    local stage=$1
    shift
    {
        printf '$'
        printf ' %q' "$@"
        printf '\n'
        "$@"
    } 2>&1 | tee "evidence/${stage}.log"
}

preflight() {
    local status=0
    printf '$ python --version\n'; "$python_bin" --version || status=1
    printf '$ nvidia-smi\n'
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi || status=1
    elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
        /usr/lib/wsl/lib/nvidia-smi || status=1
    else
        printf 'nvidia-smi unavailable\n'; status=1
    fi
    printf '$ docker version\n'; docker version || status=1
    printf '$ monai-deploy --help\n'; monai-deploy --help || status=1
    printf '$ python -m pip show monai-deploy-app-sdk holoscan-cu12 holoscan-cli\n'
    "$python_bin" -m pip show monai-deploy-app-sdk holoscan-cu12 holoscan-cli || status=1
    printf '$ python -m pip check\n'; "$python_bin" -m pip check || status=1
    printf '$ docker images\n'; docker images || status=1
    return "$status"
}

package_and_run() {
    local source=$1 name=$2 input=$3
    shift 3
    local tag="${name}-x64-workstation-dgpu-linux-amd64:1.0"
    logged "${name}_package" monai-deploy package "$source" -c "$source/app.yaml" \
        -t "$name:1.0" --platform x86_64 --cuda 12 --sdk-version 3.5.0 -l DEBUG "$@"
    logged "${name}_images" docker image ls "$tag"
    logged "${name}_inspect" docker image inspect "$tag" --format '{{.Id}} {{json .RepoTags}}'
    logged "${name}_manifest" docker run --rm "$tag" show
    logged "${name}_runner" monai-deploy run "$tag" -i "$input" -o "$PWD/evidence/${name}_map"
}

mednist_paths() {
    model=${MEDNIST_MODEL:-"$PWD/mednist_model/classifier.zip"}
    sample=${MEDNIST_INPUT:-"$PWD/mednist_input/AbdomenCT_007000.jpeg"}
    [[ -f "$model" && -f "$sample" ]] || {
        printf 'Missing MedNIST artifact. Expected %s and %s.\n' "$model" "$sample" >&2
        return 1
    }
}

case "${1:-}" in
    host)
        if [[ ! -x .venv/bin/python ]]; then
            python3.11 -m venv .venv
        fi
        # Use the homework's Python and CLI even if another environment is active.
        source .venv/bin/activate
        export PYTHON=python
        export PYTHONDONTWRITEBYTECODE=1
        logged sdk_install python -m pip install -r requirements-deploy.txt
        status=0
        for stage in preflight local1 map1 local2 map2; do
            if bash "$script" "$stage"; then
                printf '%s passed\n' "$stage"
            else
                printf '%s failed\n' "$stage" >&2
                status=1
            fi
        done
        exit "$status"
        ;;
    preflight)
        preflight 2>&1 | tee evidence/preflight.log
        ;;
    local1)
        logged lab1_baseline_local env HOLOSCAN_INPUT_PATH="$lab1_input" \
            HOLOSCAN_OUTPUT_PATH="$PWD/evidence/lab1_baseline" "$python_bin" lab1/baseline/app.py
        logged lab1_modified_local env HOLOSCAN_INPUT_PATH="$lab1_input" \
            HOLOSCAN_OUTPUT_PATH="$PWD/evidence/lab1_modified" "$python_bin" lab1/modified/app.py
        "$python_bin" "$comparison_script" images "$evidence_dir/lab1_baseline/final_output.png" \
            "$evidence_dir/lab1_modified/final_output.png" | tee "$evidence_dir/lab1_changes.json"
        ;;
    core2)
        mednist_paths
        logged lab2_official_cpu "$python_bin" lab2/modified/inference.py \
            "$model" "$sample" "$PWD/evidence/lab2_official_cpu"
        ;;
    local2)
        mednist_paths
        logged lab2_assets sha256sum "$model" "$sample"
        logged lab2_baseline_local env HOLOSCAN_INPUT_PATH="$sample" HOLOSCAN_MODEL_PATH="$model" \
            HOLOSCAN_OUTPUT_PATH="$PWD/evidence/lab2_baseline" "$python_bin" lab2/baseline/mednist_classifier_monaideploy.py
        logged lab2_modified_local env HOLOSCAN_INPUT_PATH="$sample" HOLOSCAN_MODEL_PATH="$model" \
            HOLOSCAN_OUTPUT_PATH="$PWD/evidence/lab2_modified" "$python_bin" lab2/modified
        "$python_bin" "$comparison_script" baseline-json "$evidence_dir/lab2_baseline/output.json" \
            "$evidence_dir/lab2_modified/output.json" | tee "$evidence_dir/lab2_baseline_comparison.json"
        ;;
    map1)
        package_and_run lab1/baseline simple_app "$PWD/inputs"
        package_and_run lab1/modified simple_app_modified "$PWD/inputs"
        "$python_bin" "$comparison_script" images "$evidence_dir/lab1_baseline/final_output.png" \
            "$evidence_dir/simple_app_map/final_output.png" --equal | tee "$evidence_dir/simple_app_comparison.json"
        "$python_bin" "$comparison_script" images "$evidence_dir/lab1_modified/final_output.png" \
            "$evidence_dir/simple_app_modified_map/final_output.png" --equal | tee "$evidence_dir/simple_app_modified_comparison.json"
        ;;
    map2)
        mednist_paths
        map_input=$(mktemp -d)
        trap 'rm -f -- "$map_input/$(basename -- "$sample")"; rmdir -- "$map_input"' EXIT
        cp -- "$sample" "$map_input/"
        package_and_run lab2/modified mednist_app "$map_input" --models "$model"
        "$python_bin" "$comparison_script" json "$evidence_dir/lab2_modified/output.json" \
            "$evidence_dir/mednist_app_map/output.json" | tee "$evidence_dir/mednist_app_comparison.json"
        ;;
    *)
        printf 'Usage: %s {host|preflight|local1|core2|local2|map1|map2}\n' "$0" >&2
        exit 2
        ;;
esac
