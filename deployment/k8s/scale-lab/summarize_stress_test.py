"""
Tổng hợp kết quả Stress / Breakpoint Test theo từng bậc tải (Step-Ramp).
Đọc STAGE_JSON từ log Pod stress và snapshot tài nguyên Node/Pods để tìm:
  - Peak Throughput (RPS cực đại)
  - Điểm bão hòa / điểm gãy (Breakpoint: nơi P95 tăng vọt hoặc xuất hiện lỗi)
  - Khả năng tự phục hồi ở stage cuối (Recovery)
"""

import csv
import json
import pathlib
import sys


def load_stages(log_path: pathlib.Path) -> list[dict]:
    stages = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("STAGE_JSON:"):
            stages.append(json.loads(line[len("STAGE_JSON:"):]))
    return stages


def load_snapshots(csv_path: pathlib.Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def window_stats(snaps: list[dict], t_start: float, t_end: float) -> dict:
    in_win = [s for s in snaps if t_start <= float(s["t_sec"]) <= t_end + 1.0]
    if not in_win:
        in_win = snaps
    if not in_win:
        return {"max_pods": 0, "max_triton_cpu_m": 0, "max_node_cpu_pct": "N/A", "max_node_mem_pct": "N/A"}

    pods = [int(s["ready_pods"]) for s in in_win]
    t_cpu = [int(s["triton_cpu_m"]) for s in in_win]
    n_cpu = [int(s["node_cpu_pct"]) for s in in_win if s["node_cpu_pct"].isdigit()]
    n_mem = [int(s["node_mem_pct"]) for s in in_win if s["node_mem_pct"].isdigit()]
    return {
        "max_pods": max(pods),
        "max_triton_cpu_m": max(t_cpu),
        "max_node_cpu_pct": f"{max(n_cpu)}%" if n_cpu else "N/A",
        "max_node_mem_pct": f"{max(n_mem)}%" if n_mem else "N/A",
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 summarize_stress_test.py <results_dir>")
        sys.exit(1)

    res_dir = pathlib.Path(sys.argv[1])
    stages = load_stages(res_dir / "stress_client.log")
    if not stages:
        raise RuntimeError("Không tìm thấy dòng STAGE_JSON nào trong stress_client.log")
    snaps = load_snapshots(res_dir / "stress_k8s.csv")

    merged = []
    for st in stages:
        ws = window_stats(snaps, st["t_start_s"], st["t_end_s"])
        merged.append({**st, **ws})

    # Bỏ stage recovery cuối nếu concurrency thấp hơn stage đỉnh để tìm Peak RPS đúng
    peak_stage = max(merged, key=lambda x: x["rps"])
    first_err_stage = next((x for x in merged if x["failed_requests"] > 0), None)
    recovery_stage = merged[-1] if len(merged) > 1 and merged[-1]["concurrency"] <= merged[0]["concurrency"] else None

    md = [
        "# Báo cáo Stress & Breakpoint Test trên Kubernetes (Google Cloud Shell)",
        "",
        "## Tóm tắt giới hạn hệ thống",
        f"- **Peak Throughput (Công suất tối đa):** `{peak_stage['rps']:.2f} RPS` tại Stage {peak_stage['stage']} (`{peak_stage['concurrency']}` luồng, `{peak_stage['max_pods']}` Pods Ready, Node CPU đỉnh `{peak_stage['max_node_cpu_pct']}`).",
        (
            f"- **Điểm phát sinh lỗi (Breakpoint):** Stage {first_err_stage['stage']} (`{first_err_stage['concurrency']}` luồng, error rate `{first_err_stage['error_rate_pct']}%`, mẫu lỗi: `{first_err_stage['sample_error']}`)."
            if first_err_stage
            else f"- **Tỷ lệ lỗi:** `0.00%` xuyên suốt tới mức tối đa `{max(x['concurrency'] for x in merged)}` luồng (bắt đầu bão hòa hàng đợi với P99 = `{max(x['p99_ms'] for x in merged):.1f} ms`)."
        ),
    ]
    if recovery_stage:
        md.append(
            f"- **Tự phục hồi sau bão tải (Stage {recovery_stage['stage']}, `{recovery_stage['concurrency']}` luồng):** "
            f"`error_rate={recovery_stage['error_rate_pct']}%`, `P95={recovery_stage['p95_ms']:.1f} ms`."
        )

    md.extend(
        [
            "",
            "## Bảng đường cong tải theo từng bậc (Step-Ramp Curve)",
            "",
            "| Stage | Luồng | Tổng Req | OK / Lỗi | RPS | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | Pods Ready | Triton CPU | Node CPU / RAM |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in merged:
        md.append(
            f"| {m['stage']} | {m['concurrency']} | {m['total_requests']} | "
            f"{m['ok_requests']}/{m['failed_requests']} ({m['error_rate_pct']}%) | "
            f"{m['rps']:.2f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['p99_ms']:.1f} | {m['max_ms']:.1f} | "
            f"{m['max_pods']} | {m['max_triton_cpu_m']}m | {m['max_node_cpu_pct']} / {m['max_node_mem_pct']} |"
        )

    report = "\n".join(md) + "\n"
    (res_dir / "stress_report.md").write_text(report, encoding="utf-8")

    with (res_dir / "stress_summary.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "stage", "concurrency", "duration_sec", "total_requests", "ok_requests",
            "failed_requests", "error_rate_pct", "rps", "avg_ms", "p50_ms", "p95_ms",
            "p99_ms", "max_ms", "max_pods", "max_triton_cpu_m", "max_node_cpu_pct",
            "max_node_mem_pct", "sample_error",
        ]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)

    print(report)
    print(f"Đã xuất báo cáo tại:\n  - {res_dir / 'stress_report.md'}\n  - {res_dir / 'stress_summary.csv'}")


if __name__ == "__main__":
    main()
