#!/usr/bin/env bash
# Sourced by scripts/run_labs.sh for the map1 and map2 stages.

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

case "$1" in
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
esac
