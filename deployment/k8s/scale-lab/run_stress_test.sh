#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGES_CSV="${STAGES_CSV:-5,15,30,60,100,5}"
STAGE_DURATION_SEC="${STAGE_DURATION_SEC:-45}"
SAMPLE_INTERVAL=10
OUT_DIR="${SCRIPT_DIR}/bench_results"

for arg in "$@"; do
  case "$arg" in
    --stages=*) STAGES_CSV="${arg#*=}" ;;
    --stage-sec=*) STAGE_DURATION_SEC="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [--stages=5,15,30,60,100,5] [--stage-sec=45]"
      exit 0
      ;;
    *)
      echo "Tham số không hợp lệ: $arg"
      exit 1
      ;;
  esac
done

mkdir -p "$OUT_DIR"

# shellcheck source=ensure_cloudshell_minikube.sh
source "${SCRIPT_DIR}/ensure_cloudshell_minikube.sh"

echo "=== VPR K8s Stress & Breakpoint Test ==="
echo "Stages: ${STAGES_CSV} (${STAGE_DURATION_SEC}s/stage)"
ensure_minikube_and_metrics

echo ""
echo "[1/3] Chuẩn bị Deployment Triton & Stress HPA (1 -> 8 Pods)..."
kubectl delete hpa vpr-triton-hpa vpr-api-hpa --ignore-not-found >/dev/null 2>&1 || true
kubectl apply -f "${SCRIPT_DIR}/03-triton-sim-for-cloudshell.yaml"
kubectl scale deployment/vpr-triton-deployment --replicas=1
kubectl rollout status deployment/vpr-triton-deployment --timeout=180s
preflight_triton_service

echo ""
echo "[2/3] Bắt đầu kịch bản tăng tải bậc thang (Step-Ramp Stress)..."
kubectl delete job vpr-triton-stress --ignore-not-found >/dev/null 2>&1 || true
sed -e "s/__STAGES_CSV__/${STAGES_CSV}/g" \
    -e "s/__STAGE_DURATION_SEC__/${STAGE_DURATION_SEC}/g" \
    "${SCRIPT_DIR}/06-stress-test-suite.yaml" | kubectl apply -f - >/dev/null

CSV_FILE="${OUT_DIR}/stress_k8s.csv"
echo "t_sec,ready_pods,total_pods,pending_pods,hpa_cpu_pct,triton_cpu_m,triton_mem_mi,node_cpu_pct,node_mem_pct" > "$CSV_FILE"

sample_stress_row() {
  local t_sec="$1"
  local pods_json hpa_json top_pods top_nodes
  pods_json="$(kubectl get pods -l app=vpr-triton -o json 2>/dev/null || echo '{"items":[]}')"
  hpa_json="$(kubectl get hpa vpr-triton-stress-hpa -o json 2>/dev/null || echo '{}')"
  top_pods="$(kubectl top pods -l app=vpr-triton --no-headers 2>/dev/null || true)"
  top_nodes="$(kubectl top nodes --no-headers 2>/dev/null || true)"

  PODS_JSON="$pods_json" HPA_JSON="$hpa_json" TOP_PODS="$top_pods" TOP_NODES="$top_nodes" \
  python3 - "$t_sec" >> "$CSV_FILE" <<'PY'
import json, os, sys

t_sec = sys.argv[1]
pods = json.loads(os.environ.get("PODS_JSON", "{}")).get("items", [])
total = len(pods)
ready = pending = 0
for p in pods:
    if p.get("metadata", {}).get("deletionTimestamp"):
        continue
    if p.get("status", {}).get("phase") == "Pending":
        pending += 1
    conds = p.get("status", {}).get("conditions", [])
    if any(c.get("type") == "Ready" and c.get("status") == "True" for c in conds):
        ready += 1

hpa = json.loads(os.environ.get("HPA_JSON", "{}"))
hpa_pct = "N/A"
for m in hpa.get("status", {}).get("currentMetrics", []) or []:
    res = m.get("resource", {})
    if res.get("name") == "cpu":
        val = res.get("current", {}).get("averageUtilization")
        if val is not None:
            hpa_pct = str(val)

t_cpu = t_mem = 0
for line in os.environ.get("TOP_PODS", "").splitlines():
    parts = line.split()
    if len(parts) >= 3:
        c, mem = parts[1], parts[2]
        t_cpu += int(c[:-1]) if c.endswith("m") else (int(c) * 1000 if c.isdigit() else 0)
        if mem.endswith("Mi"):
            t_mem += int(mem[:-2])
        elif mem.endswith("Gi"):
            t_mem += int(float(mem[:-2]) * 1024)

n_cpu_pct = n_mem_pct = "N/A"
for line in os.environ.get("TOP_NODES", "").splitlines():
    parts = line.split()
    if len(parts) >= 5:
        n_cpu_pct = parts[2].rstrip("%")
        n_mem_pct = parts[4].rstrip("%")
        break

print(f"{t_sec},{ready},{total},{pending},{hpa_pct},{t_cpu},{t_mem},{n_cpu_pct},{n_mem_pct}")
PY
}

NUM_STAGES="$(echo "$STAGES_CSV" | awk -F',' '{print NF}')"
TOTAL_EST=$((NUM_STAGES * STAGE_DURATION_SEC))
START_TS="$(date +%s)"

while true; do
  NOW_TS="$(date +%s)"
  ELAPSED=$((NOW_TS - START_TS))
  sample_stress_row "$ELAPSED"
  tail -n 1 "$CSV_FILE" | awk -F',' '{printf "  t=%3ss | Pods=%s/%s (Pending=%s) | HPA=%s%% | TritonCPU=%sm | NodeCPU=%s%% NodeRAM=%s%%\n", $1, $2, $3, $4, $5, $6, $8, $9}'

  JOB_DONE="$(kubectl get job vpr-triton-stress -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null || true)"
  if [ -n "$JOB_DONE" ] && [ "$ELAPSED" -ge "$TOTAL_EST" ]; then
    break
  fi
  if [ "$ELAPSED" -ge $((TOTAL_EST + 120)) ]; then
    echo "[Warn] Quá timeout chờ Stress Job."
    break
  fi
  sleep "$SAMPLE_INTERVAL"
done

kubectl wait --for=condition=complete job/vpr-triton-stress --timeout=60s >/dev/null 2>&1 || true
kubectl logs job/vpr-triton-stress > "${OUT_DIR}/stress_client.log"
kubectl describe hpa vpr-triton-stress-hpa > "${OUT_DIR}/stress_hpa_events.txt" 2>/dev/null || true

echo ""
echo "[3/3] Tổng hợp đường cong chịu tải (Stress Curve)..."
python3 "${SCRIPT_DIR}/summarize_stress_test.py" "$OUT_DIR"
