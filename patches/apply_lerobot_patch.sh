#!/usr/bin/env bash
# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.
#
# One-command LeRobot setup for RealMirror.
#
#   bash patches/apply_lerobot_patch.sh                  # benchmark / training default
#   bash patches/apply_lerobot_patch.sh --profile full   # A2 real-robot profile
#
# The two profiles are mutually exclusive; the script refuses to mix them.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
LEROBOT_DIR="${REPO_ROOT}/thirdparty/lerobot"
PIN="fe88c5942cce222c5463350d999a463b9016cf8c"
PROFILE="customizations"

usage() {
    cat <<'EOF'
Usage: bash patches/apply_lerobot_patch.sh [--profile customizations|full] [-h]

  customizations  (default) platform adaptation only: ACT/Diffusion/pi0/SmolVLA
                  tuning, local SmolVLM2 weights, temporal ensembling on.
  full            everything above plus the supertiny / supertinylang policies,
                  36-dim padding and temporal ensembling off (A2 real-robot tree).

Environment:
  LEROBOT_DIR     override the LeRobot checkout path
                  (default: <repo>/thirdparty/lerobot)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --profile) PROFILE="${2:-}"; shift 2 ;;
        --profile=*) PROFILE="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

case "${PROFILE}" in
    customizations) PATCH="${SCRIPT_DIR}/lerobot_customizations.patch" ;;
    full)           PATCH="${SCRIPT_DIR}/lerobot_supertiny_full.patch" ;;
    *) echo "Invalid --profile '${PROFILE}'. Use 'customizations' or 'full'." >&2; exit 2 ;;
esac

git -C "${LEROBOT_DIR}" rev-parse --git-dir >/dev/null 2>&1 || {
    echo "LeRobot checkout not found at ${LEROBOT_DIR}" >&2
    echo "Run first: git submodule init && git submodule update" >&2
    exit 1
}

if [ ! -f "${PATCH}" ]; then
    echo "Patch not found: ${PATCH}" >&2
    exit 1
fi

dirty="$(git -C "${LEROBOT_DIR}" status --porcelain)"
if [ -n "${dirty}" ]; then
    echo "LeRobot working tree is not clean:" >&2
    echo "${dirty}" >&2
    echo "Commit, stash or discard those changes, then re-run." >&2
    exit 1
fi

head="$(git -C "${LEROBOT_DIR}" rev-parse HEAD)"
if [ "${head}" != "${PIN}" ]; then
    echo "Checking out ${PIN:0:12} (currently ${head:0:12})..."
    git -C "${LEROBOT_DIR}" checkout "${PIN}"
fi

echo "Applying ${PATCH##*/} (profile: ${PROFILE})..."
git -C "${LEROBOT_DIR}" apply "${PATCH}"

echo "Verifying..."
if [ "${PROFILE}" = "full" ]; then
    for probe in \
        "lerobot/common/policies/supertiny/modeling_supertiny.py" \
        "lerobot/common/policies/supertinylang/modeling_supertinylang.py"; do
        [ -f "${LEROBOT_DIR}/${probe}" ] || { echo "Missing after patch: ${probe}" >&2; exit 1; }
    done
    grep -q "supertiny" "${LEROBOT_DIR}/lerobot/common/policies/factory.py" || {
        echo "supertiny is not registered in policies/factory.py" >&2; exit 1; }
    echo "  policies: supertiny, supertinylang registered"
else
    grep -q "temporal_ensemble_coeff: float | None = 0.01" \
        "${LEROBOT_DIR}/lerobot/common/policies/act/configuration_act.py" || {
        echo "customizations patch markers not found" >&2; exit 1; }
    echo "  temporal ensembling enabled, A2 dims untouched"
fi

cat <<EOF

Done. Next steps:
  \$isaac_sim_dir/python.sh -m pip install -e thirdparty/lerobot
  \$isaac_sim_dir/python.sh -m pip install -e .
EOF
