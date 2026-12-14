#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="sim"
CLEAN="false"
REPORT_FILE="${SCRIPT_DIR}/scale_lab_report.txt"

for arg in "$@"; do
  case "$arg" in
    --mode=sim|sim) MODE="sim" ;;
    --mode=real|real) MODE="real" ;;
    --clean) CLEAN="true" ;;
    -h|--help)
      echo "Usage: $0 [sim|real] [--clean]"
      echo "  sim     (default) Chế độ A: Pod Triton nhẹ, scale mượt 1->4 Pods trên Cloud Shell"
      echo "  real              Chế độ B: Pod Triton thật + tải model.pt từ Hugging Face"
      echo "  --clean           Xóa toàn bộ tài nguyên bài lab"
      exit 0
      ;;
    *)
      echo "Tham số không hợp lệ: $arg (dùng --help để xem hướng dẫn)"
      exit 1
      ;;
  esac
done

if [ "$CLEAN" = "true" ]; then
  echo "[Cleanup] Đang xóa tài nguyên scale-lab..."
  kubectl delete -f "${SCRIPT_DIR}/04-loadgen-job.yaml" --ignore-not-found
  kubectl delete -f "${SCRIPT_DIR}/01-triton-hpa.yaml" --ignore-not-found
  kubectl delete -f "${SCRIPT_DIR}/03-triton-sim-for-cloudshell.yaml" --ignore-not-found
  kubectl delete -f "${SCRIPT_DIR}/02-triton-cloudshell-real.yaml" --ignore-not-found
  echo "[Cleanup] Hoàn tất."
  exit 0
fi

# Ghi toàn bộ log ra màn hình và lưu file report để tiện gửi phân tích
exec > >(tee "$REPORT_FILE") 2>&1

echo "=== VPR K8s Autoscale Lab (mode=${MODE}) ==="
echo "Start time: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"

echo "[1/5] Kiểm tra Minikube..."
if ! minikube status >/dev/null 2>&1; then
  minikube start
fi

echo "[2/5] Bật metrics-server và chờ số liệu sẵn sàng..."
minikube addons enable metrics-server
for i in $(seq 1 24); do
  if kubectl top nodes >/dev/null 2>&1; then
    echo "metrics-server ready!"
    break
  fi
  echo "  Đang chờ metrics-server (${i}/24)..."
  sleep 5
done

echo "[3/5] Triển khai Triton (mode=${MODE}) và HPA..."
if [ "$MODE" = "real" ]; then
  kubectl apply -f "${SCRIPT_DIR}/02-triton-cloudshell-real.yaml"
else
  kubectl apply -f "${SCRIPT_DIR}/03-triton-sim-for-cloudshell.yaml"
fi
kubectl apply -f "${SCRIPT_DIR}/01-triton-hpa.yaml"

echo "  Đang chờ Pod Triton đầu tiên Ready..."
kubectl rollout status deployment/vpr-triton-deployment --timeout=600s

echo "[4/5] Khởi chạy Job bắn tải 120s vào vpr-triton-service:8000..."
kubectl delete job vpr-triton-loadgen --ignore-not-found >/dev/null 2>&1 || true
kubectl apply -f "${SCRIPT_DIR}/04-loadgen-job.yaml"

echo "[5/5] Theo dõi quá trình Scale-Up (150s) và Scale-Down (90s)..."
for tick in $(seq 1 16); do
  echo ""
  echo "--- Snapshot ${tick}/16 ($(date -u '+%H:%M:%S')) ---"
  kubectl get hpa vpr-triton-hpa --no-headers || true
  kubectl get pods -l app=vpr-triton --no-headers || true
  kubectl top pods -l app=vpr-triton --no-headers 2>/dev/null || echo "(top pods chưa có dữ liệu)"
  if [ "$tick" -lt 16 ]; then
    sleep 15
  fi
done

echo ""
echo "=== Kết quả LoadGen Job ==="
kubectl logs job/vpr-triton-loadgen || true

echo ""
echo "=== Lịch sử quyết định của HPA ==="
kubectl describe hpa vpr-triton-hpa

echo ""
echo "Hoàn tất! Toàn bộ kết quả đã lưu tại: ${REPORT_FILE}"
