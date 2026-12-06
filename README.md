# MONAI deploy labs

這個專案以 MONAI Deploy App SDK 3.5.0 實作影像處理、MedNIST 分類及 MAP 封裝。

| Lab | 實作 |
| --- | --- |
| Lab 1 | Simple Imaging App 基準版與修改版。修改版調整中值濾波並新增 Clip Operator。 |
| Lab 2 | MedNIST 基準版與四個 Operator 的修改版，輸出分類、信心分數與人工複核旗標。 |
| [Lab 3](lab3/) | 打包三個 MAP 映像、讀取 manifest、執行 Runner，並比較本機和容器輸出。 |

## 準備環境

在 Linux 或 Ubuntu／WSL 2 終端使用 Python 3.11。執行 MAP 需要 Docker、可用的 NVIDIA GPU 及 Runner 使用的 `nvidia-ctk`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-deploy.txt
```

Lab 1 的 `inputs/brain_mr_input.jpg` 來自 [MONAI Deploy App SDK 的 Simple Imaging 範例](https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/b37d0946c9b2d2e8d52e7a85134599e07e2079cf/examples/apps/simple_imaging_app)。

Lab 2 和 MedNIST MAP 使用 [MONAI 官方教學提供的資料包](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/getting_started/tutorials/mednist_app.html#executing-from-shell)。依官方說明取得 `mednist_classifier_data.zip` 後，把其中兩個檔案放到下列位置。

- `classifier.zip` → `mednist_model/classifier.zip`
- `input/AbdomenCT_007000.jpeg` → `mednist_input/AbdomenCT_007000.jpeg`

也可以透過 `MEDNIST_MODEL` 和 `MEDNIST_INPUT` 指定既有檔案。詳見 [執行腳本](scripts/run_labs.sh)。

## 執行驗證

先執行本機測試，再打包及執行 MAP。MAP 的打包與執行流程位於 [lab3/run_maps.sh](lab3/run_maps.sh)，由以下的 `map1` 和 `map2` 指令呼叫。執行記錄和比對結果會寫到 `evidence/`。

```bash
bash scripts/run_labs.sh preflight
bash scripts/run_labs.sh local1
bash scripts/run_labs.sh local2
bash scripts/run_labs.sh map1
bash scripts/run_labs.sh map2
```

如果本機匯入 Holoscan 時出現 `cudaGetDriverEntryPointByVersion` 未定義，這次作業使用下列方式載入獨立的 CUDA 12.6 runtime，再執行本機測試。

```bash
python -m pip install --no-deps --target "$PWD/.venv/cuda126" \
  'nvidia-cuda-runtime-cu12==12.6.77'
(
  export LD_PRELOAD="$PWD/.venv/cuda126/nvidia/cuda_runtime/lib/libcudart.so.12"
  bash scripts/run_labs.sh local1 &&
  bash scripts/run_labs.sh local2
)
```

作業驗證時，Simple Imaging App 的兩版各自與本機輸出逐像素一致。MedNIST 的本機與 MAP 都判為 `AbdomenCT`，信心分數差值為 0，並標記為需人工複核。
