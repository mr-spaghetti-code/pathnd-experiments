#!/usr/bin/env bash
# Agent-facing slide viewer client. Saves a PNG and prints its path plus scale info.
#   view.sh info     <ID>
#   view.sh overview <ID> [agent_tag]
#   view.sh view     <ID> <x0> <y0> <x1> <y1> [agent_tag] [enhance 0/1]   (fractions of slide width/height, 0..1)
set -euo pipefail
PORT="${NEUROSTAGE_PORT:-8765}"
OUT="${NEUROSTAGE_VIEWS:-/tmp/neurostage_views}"
mkdir -p "$OUT"
usage() { echo "usage: view.sh info <ID> | overview <ID> <TAG> | view <ID> x0 y0 x1 y1 <TAG> [enhance 0/1]   (coords are fractions 0..1)"; exit 2; }
[ $# -ge 2 ] || usage
cmd="$1"; id="$2"; shift 2
case "$cmd" in
  info) curl -s "http://127.0.0.1:$PORT/info?id=$id"; echo ;;
  overview)
    tag="${1:-}"; mkdir -p "$OUT/${tag:-untagged}"; f="$OUT/${tag:-untagged}/${id}_overview_$(date +%s%N).png"
    meta=$(curl -s -D - -o "$f" "http://127.0.0.1:$PORT/overview?id=$id&agent=$tag" | grep -i '^X-View-Meta' | cut -d' ' -f2-)
    echo "saved $f  $meta" ;;
  view)
    [ $# -ge 4 ] || usage
    x0=$1; y0=$2; x1=$3; y1=$4; tag="${5:-}"; enh="${6:-0}"
    mkdir -p "$OUT/${tag:-untagged}"; f="$OUT/${tag:-untagged}/${id}_${x0}_${y0}_${x1}_${y1}_$(date +%s%N).png"
    meta=$(curl -s -D - -o "$f" "http://127.0.0.1:$PORT/view?id=$id&x0=$x0&y0=$y0&x1=$x1&y1=$y1&agent=$tag&enhance=$enh" | grep -i '^X-View-Meta' | cut -d' ' -f2-)
    echo "saved $f  $meta" ;;
  *) echo "usage: view.sh info|overview|view ..." ; exit 1 ;;
esac
