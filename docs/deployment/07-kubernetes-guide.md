# Hướng dẫn Triển khai VPR trên Kubernetes (K8s)

Tài liệu này hướng dẫn bạn cách thiết lập và triển khai hệ thống **Visual Place Recognition (VPR)** trên môi trường Kubernetes cục bộ (sử dụng **Minikube** hoặc **Docker Desktop K8s**).

Kiến trúc này là mô hình **Hybrid Cloud (Kiến trúc lai)**:
- **FastAPI Gateway** và **Triton Inference Server** chạy trong Kubernetes (Local/On-Premise).
- **Milvus Vector Database** được host trên **Zilliz Cloud** để giảm tải dung lượng ổ cứng và RAM.

---

## 1. Yêu cầu Hệ thống
- **RAM:** Tối thiểu 16GB (khuyên dùng 32GB).
- **Phần mềm:** 
  - `Docker` hoặc `Docker Desktop`.
  - `kubectl` (Công cụ giao tiếp với Kubernetes).
  - `minikube` (Máy chủ K8s thu nhỏ) — *Bỏ qua nếu bạn dùng Kubernetes tích hợp sẵn của Docker Desktop.*

---

## 2. Chuẩn bị (Build Image & Config)

### Bước 2.1: Trỏ Docker CLI vào Minikube (Chỉ dành cho Minikube)
Để Kubernetes có thể nhìn thấy image Docker mà bạn sắp build, bạn cần trỏ terminal của bạn vào môi trường Docker bên trong Minikube:

```bash
# Khởi động Minikube (nếu chưa chạy)
minikube start --memory=8192 --cpus=4

# Trỏ Docker CLI vào Minikube
eval $(minikube docker-env)
```

### Bước 2.2: Build Docker Image cho API Gateway
Vào thư mục gốc của project (nơi chứa file `Dockerfile.api`) và chạy:

```bash
docker build -t minhmarks/vpr-api-gateway:latest -f deployment/Dockerfile.api .
```

### Bước 2.3: Chỉnh sửa thư mục Model Triton
Trong file `deployment/k8s/03-triton.yaml`, hãy tìm đến dòng `path: /path/to/your/VPR-OT/salad/deployment/triton_models` và thay thế nó bằng **đường dẫn tuyệt đối** trên máy tính của bạn trỏ tới thư mục `triton_models`.
Ví dụ: `path: /d/UIT/Research/VPR-OT/salad/deployment/triton_models` (Lưu ý cú pháp mount thư mục trên Windows).

---

## 3. Triển khai lên Kubernetes

Bây giờ bạn đã sẵn sàng biến file YAML thành các ứng dụng chạy thực tế (Pods).

### Bước 3.1: Áp dụng ConfigMap và Secrets
Đây là nơi chứa các cấu hình kết nối tới Zilliz Cloud:

```bash
kubectl apply -f deployment/k8s/01-configmap.yaml
kubectl apply -f deployment/k8s/02-secret.yaml
```

### Bước 3.2: Triển khai Triton Inference Server
```bash
kubectl apply -f deployment/k8s/03-triton.yaml
```
*Lưu ý: Image của Triton nặng khoảng 7GB, lần đầu tiên triển khai K8s sẽ phải tải nó về nên có thể mất 5-10 phút.*

Bạn có thể theo dõi tiến trình tải bằng lệnh:
```bash
kubectl get pods -w
```
Hãy đợi cho đến khi Pod `vpr-triton-deployment-xxx` hiện chữ `Running`.

### Bước 3.3: Triển khai FastAPI Gateway
```bash
kubectl apply -f deployment/k8s/04-api-gateway.yaml
```

---

## 4. Kiểm tra & Giám sát

### Kiểm tra Pods & Services
Gõ lệnh sau để xem toàn cảnh hệ thống của bạn:
```bash
kubectl get all
```
Bạn sẽ thấy 2 Pod đang chạy và 2 Service.

### Đọc Logs (Gỡ lỗi)
Nếu có lỗi xảy ra, hãy copy tên của Pod (ví dụ: `vpr-api-deployment-55d8f6d899-abcde`) và đọc log:
```bash
kubectl logs vpr-api-deployment-55d8f6d899-abcde
```

### Truy cập vào API Gateway (Swagger UI)
Vì API Gateway được cấu hình là `NodePort`, Kubernetes sẽ giấu nó phía sau một cổng ngẫu nhiên. Để lấy URL truy cập, hãy chạy:

**Dành cho Minikube:**
```bash
minikube service vpr-api-service
```
Lệnh này sẽ tự động mở trình duyệt web lên trang Swagger UI của bạn!

**Dành cho Docker Desktop:**
Truy cập `http://localhost:<NodePort>` (xem cổng NodePort bằng lệnh `kubectl get svc`).

---

## 5. Dọn dẹp (Xóa toàn bộ)
Khi bạn thực hành xong và muốn tắt để giải phóng RAM:
```bash
kubectl delete -f deployment/k8s/
```
Thao tác này sẽ dọn sạch sẽ toàn bộ môi trường Kubernetes của bạn chỉ trong 3 giây.

---

## 6. Các khái niệm cốt lõi trong Kubernetes (Áp dụng vào dự án VPR)

| Khái niệm | Ý nghĩa ngắn gọn | Ví dụ thực tế trong dự án |
|---|---|---|
| **Cluster & Node** | **Cluster** là cả cụm K8s; **Node** là từng máy chủ (ảo hoặc vật lý) chạy container bên trong cụm. | Khi chạy `minikube start`, Minikube tạo 1 Node duy nhất đóng vai trò cả quản lý lẫn chạy ứng dụng. |
| **Pod** | Đơn vị triển khai nhỏ nhất của K8s (chứa 1 hoặc nhiều container). Pod có IP riêng nhưng IP này thay đổi mỗi lần Pod khởi tạo lại. | Pod chạy FastAPI (`vpr-api-deployment-xxx`) và Pod chạy Triton (`vpr-triton-deployment-xxx`). |
| **Deployment** | Bản thiết kế khai báo trạng thái mong muốn (`replicas`, image, tài nguyên). Nếu Pod bị crash, Deployment tự động tạo Pod mới thay thế. | `03-triton.yaml` (`vpr-triton-deployment`) và `04-api-gateway.yaml` (`vpr-api-deployment`). |
| **Service** | Địa chỉ mạng/DNS cố định đứng trước nhóm Pod, giúp các thành phần gọi nhau ổn định dù IP Pod thay đổi. | `vpr-triton-service` (`ClusterIP` nội bộ: `vpr-triton-service:8000`) và `vpr-api-service` (`NodePort` mở ra ngoài). |
| **ConfigMap & Secret** | Tách biến môi trường và thông tin nhạy cảm (API key, token mã hóa Base64) ra khỏi Docker image. | `01-configmap.yaml` (`TRITON_HOST`, `MILVUS_HOST`) và `02-secret.yaml` (`MILVUS_TOKEN`, `API_KEY`). |
| **Volume** | Cơ chế gắn thư mục/ổ đĩa vào container để dữ liệu không mất khi container restart. | `03-triton.yaml` dùng `hostPath` gắn `triton_models` vào `/models` trong Triton container. |
| **Namespace** | "Thư mục ảo" dùng để phân tách tài nguyên các môi trường/dịch vụ khác nhau trong cùng 1 Cluster. | Mặc định là `default`; các thành phần hệ thống K8s nằm ở `kube-system`. |
| **Probes** | Cơ chế kiểm tra sức khỏe container: `startupProbe` (chờ khởi động/load model), `readinessProbe` (sẵn sàng nhận traffic), `livenessProbe` (còn sống hay cần restart). | Rất quan trọng với AI Server vì Triton cần thời gian load `model.pt` trước khi nhận request. |
| **HPA** | *HorizontalPodAutoscaler* — tự động tăng/giảm số lượng `replicas` của Pod dựa trên CPU, RAM hoặc custom metrics (Prometheus/KEDA). | Tự tăng số Pod `vpr-api-deployment` khi lượng ảnh upload tăng cao. |

---

## 7. Các lệnh `kubectl` & `minikube` cơ bản hay dùng

### Kiểm tra trạng thái hệ thống
```bash
# Xem thông tin cụm và danh sách Node
kubectl cluster-info
kubectl get nodes

# Xem toàn bộ Pod, Service, Deployment trong namespace hiện tại
kubectl get all

# Xem danh sách Pod kèm IP và Node đang chạy
kubectl get pods -o wide

# Xem mức tiêu thụ CPU / RAM của từng Pod (cần bật metrics-server)
kubectl top pods
```

### Debug & Xem Log khi Pod bị lỗi
```bash
# Xem chi tiết trạng thái, lý do Pod kẹt ở Pending / ImagePullBackOff / CrashLoopBackOff
kubectl describe pod <ten-pod>

# Xem log realtime của một Pod hoặc Deployment
kubectl logs <ten-pod> -f
kubectl logs deployment/vpr-api-deployment -f

# Xem log của container trước khi bị crash/restart (rất hữu ích khi dính OOMKilled)
kubectl logs <ten-pod> --previous

# Xem các sự kiện gần nhất trong cluster theo thứ tự thời gian
kubectl get events --sort-by=.metadata.creationTimestamp
```

### Thao tác bên trong Pod & Mở cổng truy cập
```bash
# Mở shell vào bên trong container đang chạy để kiểm tra file/kết nối mạng
kubectl exec -it <ten-pod> -- /bin/bash

# Chuyển tiếp cổng từ máy host/Cloud Shell vào Service trong K8s
kubectl port-forward service/vpr-api-service 8080:80
```

### Scale, Cập nhật & Rollback
```bash
# Tăng/giảm thủ công số lượng Pod của FastAPI lên 3
kubectl scale deployment vpr-api-deployment --replicas=3

# Theo dõi tiến trình cập nhật (Rolling Update)
kubectl rollout status deployment/vpr-api-deployment

# Khởi động lại toàn bộ Pod (ví dụ sau khi sửa ConfigMap)
kubectl rollout restart deployment/vpr-api-deployment

# Quay lại phiên bản Deployment trước đó nếu bản mới bị lỗi
kubectl rollout undo deployment/vpr-api-deployment
```

### Quản lý Minikube & Giao diện Dashboard
```bash
# Kiểm tra trạng thái, tạm dừng hoặc xóa hẳn cụm Minikube
minikube status
minikube stop
minikube delete

# Bật metrics-server (để dùng kubectl top và HPA)
minikube addons enable metrics-server

# Mở giao diện Web Dashboard chính thức của Kubernetes
minikube dashboard
```
