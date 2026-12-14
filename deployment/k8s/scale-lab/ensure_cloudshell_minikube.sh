#!/usr/bin/env bash
# Shared helper sourced by run_scale_lab.sh and benchmark_hpa_compare.sh

ensure_minikube_and_metrics() {
  if ! minikube status >/dev/null 2>&1; then
    minikube start
  fi

  # Cloud Shell minimal kernels (e.g. 6.18.x) lack br_netfilter, causing ClusterIP & CoreDNS replies
  # over bridge CNI to drop unless kube-proxy sets iptables.masqueradeAll=true.
  if ! minikube ssh -- "test -e /proc/sys/net/bridge/bridge-nf-call-iptables" >/dev/null 2>&1; then
    if ! kubectl get cm kube-proxy -n kube-system -o yaml 2>/dev/null | grep -q "masqueradeAll: true"; then
      echo "[NetFix] Phát hiện thiếu br_netfilter -> bật kube-proxy masqueradeAll: true cho Cloud Shell..."
      kubectl get cm kube-proxy -n kube-system -o yaml \
        | sed 's/masqueradeAll: false/masqueradeAll: true/' \
        | kubectl apply -f - >/dev/null
      kubectl rollout restart ds/kube-proxy -n kube-system >/dev/null
      kubectl rollout status ds/kube-proxy -n kube-system --timeout=120s
    fi
  fi

  minikube addons enable metrics-server >/dev/null
  for i in $(seq 1 24); do
    if kubectl top nodes >/dev/null 2>&1; then
      return 0
    fi
    echo "Đang chờ metrics-server (${i}/24)..."
    sleep 5
  done
  echo "[Warn] metrics-server phản hồi chậm, tiếp tục..."
}

preflight_triton_service() {
  echo "[Preflight] Kiểm tra kết nối DNS + ClusterIP tới vpr-triton-service:8000..."
  kubectl delete pod vpr-preflight --ignore-not-found >/dev/null 2>&1 || true
  if ! kubectl run vpr-preflight --rm -i --restart=Never \
      --image=python:3.10-slim --image-pull-policy=IfNotPresent \
      -- python -c "import urllib.request; s = urllib.request.urlopen('http://vpr-triton-service:8000/v2/health/ready', timeout=5).status; assert s == 200; print('Preflight OK:', s)"; then
    echo "Lỗi: Pod không gọi được http://vpr-triton-service:8000/v2/health/ready. Dừng benchmark!"
    exit 1
  fi
}
