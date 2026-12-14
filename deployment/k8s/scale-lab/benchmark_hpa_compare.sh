#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="sim"
CONCURRENCY="${CONCURRENCY:-10}"
DURATION_SEC="${DURATION_SEC:-150}"
SAMPLE_INTERVAL=10
OUT_DIR="${SCRIPT_DIR}/bench_results"

for arg in "$@"; do
  case "$arg" in
    --mode=sim|sim) MODE="sim" ;;
    --mode=real|real) MODE="real" ;;
    --concurrency=*) CONCURRENCY="${arg#*=}" ;;
    --duration=*) DURATION_SEC="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [sim|real] [--concurrency=10] [--duration=150]"
      exit 0
      ;;
    *)
      echo "Tham số không hợp lệ: $arg"
      exit 1
      ;;
  esac
done

mkdir -p "$OUT_DIR"

sample_k8s_row() {
  local t_sec="$1"
  local scenario="$2"
  local csv_file="$3"

  local pods_json hpa_json top_out
  pods_json="$(kubectl get pods -l app=vpr-triton -o json 2>/dev/null || echo '{"items":[]}')"
  hpa_json="$(kubectl get hpa vpr-triton-hpa -o json 2>/dev/null || echo '{}')"
  top_out="$(kubectl top pods -l app=vpr-triton --no-headers 2>/dev/null || true)"

  PODS_JSON="$pods_json" HPA_JSON="$hpa_json" TOP_OUT="$top_out" \
  python3 - "$t_sec" "$scenario" >> "$csv_file" <<'PY'
import json, os, sys

t_sec, scenario = sys.argv[1], sys.argv[2]
pods = json.loads(os.environ.get("PODS_JSON", "{}")).get("items", [])
total_pods = len(pods)
ready_pods = 0
for p in pods:
    if p.get("metadata", {}).get("deletionTimestamp"):
        continue
    conds = p.get("status", {}).get("conditions", [])
    if any(c.get("type") == "Ready" and c.get("status") == "True" for c in conds):
        ready_pods += 1

hpa = json.loads(os.environ.get("HPA_JSON", "{}"))
hpa_cpu_pct = "N/A"
for m in hpa.get("status", {}).get("currentMetrics", []) or []:
    res = m.get("resource", {})
    if res.get("name") == "cpu":
        val = res.get("current", {}).get("averageUtilization")
        if val is not None:
            hpa_cpu_pct = str(val)

cpu_m = 0
mem_mi = 0
for line in os.environ.get("TOP_OUT", "").splitlines():
    parts = line.split()
    if len(parts) >= 3:
        c, mem = parts[1], parts[2]
        if c.endswith("m"):
            cpu_m += int(c[:-1])
        elif c.isdigit():
            cpu_m += int(c) * 1000
        if mem.endswith("Mi"):
            mem_mi += int(mem[:-2])
        elif mem.endswith("Gi"):
            mem_mi += int(float(mem[:-2]) * 1024)
        elif mem.endswith("Ki"):
            mem_mi += max(1, int(mem[:-2]) // 1024)

print(f"{t_sec},{scenario},{ready_pods},{total_pods},{hpa_cpu_pct},{cpu_m},{mem_mi}")
PY
}

run_phase() {
  local scenario="$1"
  local job_name="$2"
  local csv_file="${OUT_DIR}/${scenario}_k8s.csv"
  local json_file="${OUT_DIR}/${scenario}_client.json"

  echo "t_sec,scenario,ready_pods,total_pods,hpa_cpu_pct,cpu_millicores,memory_mi" > "$csv_file"

  kubectl delete job "$job_name" --ignore-not-found >/dev/null 2>&1 || true
  sed -e "s/__JOB_NAME__/${job_name}/g" \
      -e "s/__CONCURRENCY__/${CONCURRENCY}/g" \
      -e "s/__DURATION_SEC__/${DURATION_SEC}/g" \
      "${SCRIPT_DIR}/05-benchmark-job-template.yaml" | kubectl apply -f - >/dev/null

  echo "  [${scenario}] Đang bắn tải (${CONCURRENCY} luồng x ${DURATION_SEC}s) và ghi metric mỗi ${SAMPLE_INTERVAL}s..."
  local start_ts now_ts elapsed job_done
  start_ts="$(date +%s)"

  while true; do
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    sample_k8s_row "$elapsed" "$scenario" "$csv_file"
    tail -n 1 "$csv_file" | awk -F',' '{printf "    t=%3ss | Pods Ready=%s/%s | HPA CPU=%s%% | Total CPU=%sm | RAM=%sMi\n", $1, $3, $4, $5, $6, $7}'

    job_done="$(kubectl get job "$job_name" -o jsonpath='{.status.succeeded}{.status.failed}' 2>/dev/null || true)"
    if [ -n "$job_done" ] && [ "$elapsed" -ge "$DURATION_SEC" ]; then
      break
    fi
    if [ "$elapsed" -ge $((DURATION_SEC + 90)) ]; then
      echo "    [Warn] Quá timeout chờ Job hoàn tất."
      break
    fi
    sleep "$SAMPLE_INTERVAL"
  done

  kubectl wait --for=condition=complete "job/${job_name}" --timeout=60s >/dev/null 2>&1 || true
  local raw_log bench_line
  raw_log="$(kubectl logs "job/${job_name}" 2>/dev/null || true)"
  bench_line="$(printf '%s\n' "$raw_log" | grep '^BENCH_JSON:' | tail -n 1 || true)"
  if [ -z "$bench_line" ]; then
    echo "Lỗi: không đọc được BENCH_JSON từ job/${job_name}"
    printf '%s\n' "$raw_log"
    exit 1
  fi
  printf '%s\n' "${bench_line#BENCH_JSON:}" > "$json_file"
  echo "  [${scenario}] Client result: $(cat "$json_file")"
}

echo "=== VPR K8s A/B Benchmark: Không HPA vs Có HPA (mode=${MODE}) ==="
if ! minikube status >/dev/null 2>&1; then
  minikube start
fi
minikube addons enable metrics-server >/dev/null
for i in $(seq 1 24); do
  if kubectl top nodes >/dev/null 2>&1; then
    break
  fi
  echo "Đang chờ metrics-server (${i}/24)..."
  sleep 5
done

echo ""
echo "[1/4] Chuẩn bị Deployment Triton (mode=${MODE})..."
if [ "$MODE" = "real" ]; then
  kubectl apply -f "${SCRIPT_DIR}/02-triton-cloudshell-real.yaml"
else
  kubectl apply -f "${SCRIPT_DIR}/03-triton-sim-for-cloudshell.yaml"
fi

echo ""
echo "[2/4] PHA 1 — BASELINE (KHÔNG HPA, cố định 1 Pod)..."
kubectl delete -f "${SCRIPT_DIR}/01-triton-hpa.yaml" --ignore-not-found >/dev/null 2>&1 || true
kubectl scale deployment/vpr-triton-deployment --replicas=1
kubectl rollout status deployment/vpr-triton-deployment --timeout=600s
sleep 10
run_phase "baseline" "vpr-bench-baseline"

echo ""
echo "[3/4] Cooldown 25s trước khi chạy Pha 2..."
sleep 25

echo ""
echo "[4/4] PHA 2 — AUTOSCALE (CÓ HPA: 1 -> 4 Pods)..."
kubectl apply -f "${SCRIPT_DIR}/01-triton-hpa.yaml"
sleep 15
run_phase "hpa" "vpr-bench-hpa"

kubectl describe hpa vpr-triton-hpa > "${OUT_DIR}/hpa_events.txt" 2>/dev/null || true

echo ""
echo "=== TỔNG HỢP BẢNG SO SÁNH METRICS ==="
python3 "${SCRIPT_DIR}/summarize_hpa_benchmark.py" "$OUT_DIR"
