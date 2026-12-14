# Kịch bản thực hành: Ép Kubernetes trên Google Cloud Shell tự động scale Pod Triton (HPA)

Tài liệu này hướng dẫn dựng kịch bản **Horizontal Pod Autoscaler (HPA)** để ép Kubernetes (`minikube`) trên **Google Cloud Shell** tự động nhân bản thêm **Pod Triton** (`vpr-triton-deployment`) từ `1 → 2 → 3 → 4` Pods khi tải tăng đột biến, rồi tự thu hồi về `1` Pod khi hết tải.

---

## Cách chạy nhanh 1 lệnh trên Google Cloud Shell

Sau khi đẩy code lên Git và `git pull` (hoặc upload thư mục `deployment/k8s/scale-lab/`) vào Cloud Shell, bạn chỉ cần chạy đúng **1 lệnh** dưới đây:

```bash
chmod +x deployment/k8s/scale-lab/run_scale_lab.sh
./deployment/k8s/scale-lab/run_scale_lab.sh
```

Script sẽ tự động: bật Minikube + `metrics-server`, triển khai **Chế độ A** + HPA, bắn tải `120s`, chụp lại các mốc scale-up (`1 → 4` Pods) lẫn scale-down, và lưu toàn bộ log vào file `deployment/k8s/scale-lab/scale_lab_report.txt` để bạn kiểm tra hoặc gửi lại phân tích.

- Muốn thử **Chế độ B** (Triton thật tải `model.pt`): `./deployment/k8s/scale-lab/run_scale_lab.sh real`
- Muốn dọn dẹp sau khi test xong: `./deployment/k8s/scale-lab/run_scale_lab.sh --clean`

### Chạy Benchmark A/B tự động (Không HPA vs Có HPA) & Xuất bảng Metrics

Để đo định lượng sự khác biệt về **RPS, P50/P95/P99 latency, Error Rate, CPU/RAM và số Pod** trước và sau khi bật HPA, chạy 1 lệnh:

```bash
chmod +x deployment/k8s/scale-lab/benchmark_hpa_compare.sh
./deployment/k8s/scale-lab/benchmark_hpa_compare.sh
```

Script tự chạy 2 pha giống hệt nhau về tải (`10 luồng × 150s`), pha 1 tắt HPA (`1 Pod`), pha 2 bật HPA (`1 → 4 Pods`), rồi xuất bảng tổng hợp ra terminal và lưu tại `deployment/k8s/scale-lab/bench_results/`:
- `comparison_report.md`: Bảng so sánh Markdown + chuỗi thời gian scale.
- `comparison_summary.csv` & `timeseries.csv`: Dữ liệu CSV để vẽ biểu đồ.

### Chạy Stress & Breakpoint Test (Đẩy tối đa công suất Node `1 → 8` Pods)

Để tìm **Peak RPS**, **điểm bão hòa CPU của VM**, **ngưỡng gãy (Breakpoint)** khi tăng tải bậc thang `5 → 15 → 30 → 60 → 100 → 5` luồng (`45s`/bậc) và kiểm tra **tự phục hồi**:

```bash
./deployment/k8s/scale-lab/run_stress_test.sh
```

Kết quả được tổng hợp tại `deployment/k8s/scale-lab/bench_results/stress_report.md` và `stress_summary.csv`.

---

## Tổng quan 2 chế độ thực hành

Các file thiết lập nằm sẵn trong thư mục `deployment/k8s/scale-lab/`:

| File | Mục đích |
|---|---|
| `01-triton-hpa.yaml` | Chính sách HPA (`autoscaling/v2`) đẩy `vpr-triton-deployment` từ **1 → 4 Pods** khi CPU vượt **50%**. |
| `03-triton-sim-for-cloudshell.yaml` | **[Chế độ A - Khuyên dùng trên Cloud Shell]** Pod Triton giả lập chuẩn giao thức HTTP v2 (`/v2/health/ready`, `/v2/models/vpr_encoder/versions/1/infer`), dùng `64Mi` RAM & `100m` CPU nên **chắc chắn scale thành công lên 4 Pods** trên Cloud Shell mà không sập VM. |
| `02-triton-cloudshell-real.yaml` | **[Chế độ B - Triton thật + `model.pt`]** Dùng `initContainer` kéo `model.pt` từ Hugging Face `minhmarks/SPlace` vào `emptyDir` (không cần upload `1.79 GB` vào `$HOME`). Dùng để test tải thật hoặc quan sát hiện tượng Pod #2 báo `Pending` / `OOMKilled` khi VM Cloud Shell thiếu RAM. |
| `04-loadgen-job.yaml` | K8s `Job` bắn tải song song trực tiếp vào `http://vpr-triton-service:8000` bên trong cluster. |
| `load_test_scale.py` | Script Python chạy ngoài (Cloud Shell/local) hỗ trợ cả `--mode triton` và `--mode api`. |

> **Tại sao nên dùng `04-loadgen-job.yaml` bên trong cụm thay vì `kubectl port-forward`?**
> Trong Kubernetes, `kubectl port-forward service/vpr-triton-service` chỉ giữ kết nối tới **1 Pod duy nhất**. Khi HPA tạo Pod #2 và #3, traffic qua `port-forward` vẫn dồn vào Pod #1. Chạy `Job` ngay trong cụm K8s gọi tới `vpr-triton-service:8000` sẽ giúp `kube-proxy` chia tải đều sang mọi Pod Triton mới sinh ra.

---

## Bước 1: Khởi động Minikube và bật `metrics-server`

Trên Google Cloud Shell (đứng tại thư mục `salad/`):

```bash
# 1. Khởi động cụm K8s (nếu chưa chạy)
minikube start

# 2. BẮT BUỘC: Bật metrics-server để K8s đo được % CPU của từng Pod cho HPA
minikube addons enable metrics-server

# 3. Kiểm tra metrics-server đã chạy chưa (đợi tới khi STATUS là Running)
kubectl get pods -n kube-system | grep metrics-server
```

*(Đợi khoảng 30–60 giây cho `metrics-server` thu thập xong số liệu ban đầu, kiểm tra bằng lệnh `kubectl top nodes` không còn báo lỗi.)*

---

## Bước 2: Triển khai Triton + Chính sách HPA

### Chế độ A: Thực hành scale mượt lên 4 Pods trên Cloud Shell (Khuyên dùng)

```bash
# Áp dụng ConfigMap & Secret chung (nếu bạn muốn chạy kèm cả FastAPI Gateway)
kubectl apply -f deployment/k8s/01-configmap.yaml
kubectl apply -f deployment/k8s/02-secret.yaml

# Triển khai Pod Triton nhẹ (Sim chuẩn giao thức v2)
kubectl apply -f deployment/k8s/scale-lab/03-triton-sim-for-cloudshell.yaml

# Áp dụng HorizontalPodAutoscaler cho vpr-triton-deployment
kubectl apply -f deployment/k8s/scale-lab/01-triton-hpa.yaml
```

*(Nếu muốn chạy kèm FastAPI Gateway để test end-to-end từ Swagger/Web, đảm bảo đã build `vpr-api-gateway:latest` bằng `eval $(minikube docker-env)` rồi chạy thêm `kubectl apply -f deployment/k8s/04-api-gateway.yaml`.)*

### Chế độ B (Tùy chọn nâng cao): Ép Triton thật tải `model.pt` từ Hugging Face
Nếu muốn thử với container Triton thật (`nvcr.io/nvidia/tritonserver:24.05-py3` + `--allow-gpu-metrics=false`):

```bash
kubectl apply -f deployment/k8s/scale-lab/02-triton-cloudshell-real.yaml
kubectl apply -f deployment/k8s/scale-lab/01-triton-hpa.yaml
```
*Lưu ý:* Lần đầu sẽ kéo image ~7 GB và tải `model.pt` ~1.79 GB. Nếu VM Cloud Shell không đủ RAM cho 2 Pod Triton thật cùng lúc, bạn sẽ thấy Pod #2 kẹt ở `Pending` (`Insufficient memory`) — chạy `kubectl describe pod <tên-pod>` để quan sát trực tiếp lý do K8s từ chối xếp lịch trên 1 Node.

---

## Bước 3: Mở màn hình theo dõi & Bắn tải

Để quan sát trực quan nhất trên Google Cloud Shell, bạn có thể bấm dấu **`+`** ở thanh tab Cloud Shell để mở **2 tab terminal**:

**Tab 1 — Theo dõi HPA và số lượng Pod theo thời gian thực:**
```bash
# Kiểm tra trạng thái HPA liên tục (chú ý cột TARGETS và REPLICAS)
kubectl get hpa vpr-triton-hpa -w
```
*(Hoặc mở thêm tab nữa chạy `kubectl get pods -w` để nhìn từng Pod Triton mới chuyển từ `ContainerCreating` → `Running`.)*

**Tab 2 — Kích hoạt Job bắn tải liên tục 120 giây:**
```bash
# Xóa Job cũ nếu chạy lại lần 2
kubectl delete job vpr-triton-loadgen --ignore-not-found

# Bắn 8 luồng song song vào vpr-triton-service:8000 trong 120 giây
kubectl apply -f deployment/k8s/scale-lab/04-loadgen-job.yaml

# Xem log tiến độ của Load Generator
kubectl logs -f job/vpr-triton-loadgen
```

---

## Bước 4: Quan sát kết quả mong đợi

1. **Sau ~15–30 giây:**
   - Trong Tab 1 (`kubectl get hpa vpr-triton-hpa -w`), cột `TARGETS` nhảy từ `cpu: 0%/50%` lên **`cpu: 250%/50%`** (hoặc cao hơn).
   - K8s HPA tính toán vượt ngưỡng `50%` và tự động tăng `REPLICAS` từ `1 → 3 → 4`.
   - Kiểm tra mức tiêu thụ thực tế chia đều giữa các Pod:
     ```bash
     kubectl top pods
     ```
2. **Sau 120 giây (Job bắn tải kết thúc):**
   - CPU các Pod Triton giảm về `~0%`.
   - Sau khoảng `60s` ổn định (`stabilizationWindowSeconds: 60`), HPA tự động thu hồi dần Pods từ **`4 → 3 → 2 → 1`**.

3. **Kiểm tra lịch sử quyết định scale của Kubernetes:**
   ```bash
   kubectl describe hpa vpr-triton-hpa
   ```
   Phần **`Events:`** ở cuối sẽ ghi rõ dấu mốc thời gian Kubernetes quyết định `New size: 3`, `New size: 4` và lý do (`cpu resource utilization above target`) — rất hữu ích để chụp màn hình làm bằng chứng cho portfolio/CV.

---

## Dọn dẹp sau bài lab

```bash
kubectl delete -f deployment/k8s/scale-lab/04-loadgen-job.yaml --ignore-not-found
kubectl delete -f deployment/k8s/scale-lab/01-triton-hpa.yaml --ignore-not-found
kubectl delete -f deployment/k8s/scale-lab/03-triton-sim-for-cloudshell.yaml --ignore-not-found
```
