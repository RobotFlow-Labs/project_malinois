#!/usr/bin/env bash
# MALINOIS dataset acquisition helper.
#
# Safe-by-default behavior:
# - dry-run by default
# - requires BOTH --execute and ANIMA_DOWNLOAD_GATE=OPEN for network downloads
# - shared dataset volume is always checked first
set -euo pipefail

SHARED_ROOT="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
MODE="dry-run"
DATASET="all"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/download_data.sh [--dry-run] [--execute] [--dataset DATASET_ID]

Options:
  --dry-run            Print what would happen (default).
  --execute            Perform downloads for missing datasets (requires ANIMA_DOWNLOAD_GATE=OPEN).
  --dataset ID         One dataset ID or "all" (default: all).
  -h, --help           Show this help.

Gate:
  For safety, real downloads only run when both are true:
  1) --execute
  2) ANIMA_DOWNLOAD_GATE=OPEN

Examples:
  bash scripts/download_data.sh --dry-run
  ANIMA_DOWNLOAD_GATE=OPEN bash scripts/download_data.sh --execute --dataset visdrone_det_train
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --execute)
      MODE="execute"
      shift
      ;;
    --dataset)
      DATASET="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ ! -d "${SHARED_ROOT}" ]]; then
  echo "ERROR: Shared dataset volume not mounted: ${SHARED_ROOT}" >&2
  exit 1
fi

declare -A DATASET_PATHS
declare -A DATASET_URLS
declare -A DATASET_NOTES

# Public datasets (direct URLs where stable; manual where licensing/gating applies).
DATASET_PATHS[visdrone_det_train]="wave10_staging/visdrone/VisDrone2019-DET-train.zip"
DATASET_URLS[visdrone_det_train]="https://github.com/VisDrone/VisDrone-Dataset/raw/master/VisDrone2019-DET-train.zip"
DATASET_NOTES[visdrone_det_train]="VisDrone detection train split."

DATASET_PATHS[visdrone_det_val]="wave10_staging/visdrone/VisDrone2019-DET-val.zip"
DATASET_URLS[visdrone_det_val]="https://github.com/VisDrone/VisDrone-Dataset/raw/master/VisDrone2019-DET-val.zip"
DATASET_NOTES[visdrone_det_val]="VisDrone detection val split."

DATASET_PATHS[uavdt]="wave10_staging/uavdt/UAV-benchmark-M.zip"
DATASET_URLS[uavdt]="http://uavdt.nuaa.edu.cn/data/UAV-benchmark-M.zip"
DATASET_NOTES[uavdt]="UAVDT official host has intermittent availability."

DATASET_PATHS[anti_uav_rgbt]="wave10_staging/anti_uav/Anti-UAV-RGBT.zip"
DATASET_URLS[anti_uav_rgbt]="MANUAL"
DATASET_NOTES[anti_uav_rgbt]="Use Anti-UAV official Google Drive/Baidu links."

DATASET_PATHS[dronevehicle]="wave10_staging/dronevehicle/DroneVehicle.zip"
DATASET_URLS[dronevehicle]="MANUAL"
DATASET_NOTES[dronevehicle]="Use official DroneVehicle release source."

DATASET_PATHS[seadronessee]="wave10_staging/seadronessee/SeaDronesSee.zip"
DATASET_URLS[seadronessee]="MANUAL"
DATASET_NOTES[seadronessee]="Use official SeaDronesSee release source."

DATASET_PATHS[mega_uav_1_8m]="internal/mega_uav_1_8m"
DATASET_URLS[mega_uav_1_8m]="INTERNAL"
DATASET_NOTES[mega_uav_1_8m]="Internal dataset, no public download."

is_ready() {
  local p="$1"
  if [[ -f "$p" ]]; then
    [[ -s "$p" ]]
    return
  fi
  if [[ -d "$p" ]]; then
    find "$p" -mindepth 1 -print -quit | grep -q .
    return
  fi
  return 1
}

download_file() {
  local url="$1"
  local out="$2"
  mkdir -p "$(dirname "$out")"

  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --connect-timeout 15 -o "$out" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$out" "$url"
  else
    echo "ERROR: neither curl nor wget is available." >&2
    return 1
  fi
}

process_dataset() {
  local id="$1"
  local rel_path="${DATASET_PATHS[$id]:-}"
  local url="${DATASET_URLS[$id]:-}"
  local note="${DATASET_NOTES[$id]:-}"

  if [[ -z "$rel_path" ]]; then
    echo "[ERROR] Unknown dataset id: $id" >&2
    return 1
  fi

  local target="${SHARED_ROOT}/${rel_path}"
  echo
  echo "=== ${id} ==="
  echo "Target: ${target}"
  [[ -n "$note" ]] && echo "Note: ${note}"

  if is_ready "$target"; then
    echo "Status: PRESENT (skipping)"
    return 0
  fi

  echo "Status: MISSING"
  if [[ "$MODE" == "dry-run" ]]; then
    echo "Action: would acquire from ${url}"
    return 0
  fi

  if [[ "${ANIMA_DOWNLOAD_GATE:-}" != "OPEN" ]]; then
    echo "ERROR: download gate closed. Export ANIMA_DOWNLOAD_GATE=OPEN to execute." >&2
    return 1
  fi

  case "$url" in
    MANUAL)
      echo "Manual action required for ${id}. No direct URL configured."
      return 0
      ;;
    INTERNAL)
      echo "Internal dataset ${id} must be provisioned by data ops."
      return 0
      ;;
    "")
      echo "ERROR: no source configured for ${id}" >&2
      return 1
      ;;
    *)
      echo "Downloading: ${url}"
      download_file "$url" "$target"
      echo "Done: ${target}"
      return 0
      ;;
  esac
}

ids=()
if [[ "$DATASET" == "all" ]]; then
  ids=("${!DATASET_PATHS[@]}")
  IFS=$'\n' ids=($(printf '%s\n' "${ids[@]}" | sort))
  unset IFS
else
  ids=("$DATASET")
fi

echo "MALINOIS dataset check"
echo "Shared root: ${SHARED_ROOT}"
echo "Mode: ${MODE}"
echo "Dataset selector: ${DATASET}"

for id in "${ids[@]}"; do
  process_dataset "$id"
done

echo
echo "Dataset pass complete."
