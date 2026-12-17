#!/usr/bin/env bash
# OMLXC 入口演示。
# 运行：cd omostation-omlxc && uv run bash examples/omlxc_demo.sh
set -euo pipefail
echo "== status ==";  uv run omlxc status || true
echo; echo "== nodes =="; uv run omlxc nodes || true
echo; echo "== guide =="; uv run omlxc guide || true
echo; echo "== doctor =="; uv run omlxc doctor || true
