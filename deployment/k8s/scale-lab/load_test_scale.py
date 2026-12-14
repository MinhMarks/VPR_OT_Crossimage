"""
Load generator script (chỉ dùng Python stdlib, không cần cài thư viện ngoài).

Hai chế độ chạy:
  1) --mode triton : Bắn thẳng vào Triton v2 endpoint (vd: qua port-forward 8000:8000).
  2) --mode api    : Bắn qua FastAPI Gateway (/api/v1/retrieve) kèm ảnh JPEG giả lập.

Lưu ý Kubernetes:
  `kubectl port-forward service/...` thường ghim kết nối vào 1 Pod duy nhất.
  Để thấy HPA chia tải đều sang Pod mới trong bài lab, nên dùng `04-loadgen-job.yaml`
  chạy bên trong cụm K8s (gọi thẳng ClusterIP `vpr-triton-service:8000`).
"""

import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Ảnh PNG 1x1 hợp lệ tối giản để test endpoint upload ảnh của FastAPI
MINI_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/w8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def build_triton_payload() -> bytes:
    return json.dumps(
        {
            "inputs": [
                {
                    "name": "input__0",
                    "datatype": "FP32",
                    "shape": [1, 3, 2, 2],
                    "data": [0.0] * 12,
                }
            ],
            "outputs": [
                {"name": "output__0", "parameters": {"binary_data": True}}
            ],
        }
    ).encode("utf-8")


def build_multipart(image_bytes: bytes, top_k: int) -> tuple[bytes, str]:
    boundary = "----VPRLoadTestBoundary7MA4YWxkTrZu0gW"
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="query.png"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8"),
        image_bytes,
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="top_k"\r\n\r\n{top_k}\r\n'
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="VPR K8s Autoscale Load Generator")
    parser.add_argument("--mode", choices=["triton", "api"], default="triton")
    parser.add_argument("--url", default=None, help="Base URL (vd: http://127.0.0.1:8000)")
    parser.add_argument("--api-key", default="2959537a8c2d7c9e6b4d1a7c5f2e8d0b")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--duration", type=int, default=90, help="Seconds")
    args = parser.parse_args()

    if args.mode == "triton":
        base = (args.url or "http://127.0.0.1:8000").rstrip("/")
        target = f"{base}/v2/models/vpr_encoder/versions/1/infer"
        body = build_triton_payload()
        ctype = "application/json"
        headers = {"Content-Type": ctype}
    else:
        base = (args.url or "http://127.0.0.1:8080").rstrip("/")
        target = f"{base}/api/v1/retrieve"
        body, ctype = build_multipart(base64.b64decode(MINI_PNG_B64), top_k=5)
        headers = {"Content-Type": ctype, "X-API-Key": args.api_key}

    stop_at = time.time() + args.duration

    def worker() -> tuple[list[float], int, int]:
        lats: list[float] = []
        ok = err = 0
        while time.time() < stop_at:
            t0 = time.perf_counter()
            req = urllib.request.Request(target, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    resp.read()
                    if resp.status == 200:
                        ok += 1
                    else:
                        err += 1
            except urllib.error.HTTPError as e:
                e.read()
                err += 1
            except Exception:
                err += 1
            lats.append((time.perf_counter() - t0) * 1000.0)
        return lats, ok, err

    print(f"[LoadGen] mode={args.mode} target={target} concurrency={args.concurrency} duration={args.duration}s")
    t_start = time.perf_counter()
    all_lats: list[float] = []
    total_ok = total_err = 0

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for lats, ok, err in pool.map(lambda _: worker(), range(args.concurrency)):
            all_lats.extend(lats)
            total_ok += ok
            total_err += err

    elapsed = max(1e-6, time.perf_counter() - t_start)
    print(
        f"[Result] total={total_ok + total_err} ok={total_ok} err={total_err} "
        f"rps={total_ok / elapsed:.2f} p50={percentile(all_lats, 50):.1f}ms "
        f"p95={percentile(all_lats, 95):.1f}ms"
    )


if __name__ == "__main__":
    main()
