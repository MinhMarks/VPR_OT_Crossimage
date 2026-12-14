"""
Tổng hợp số liệu A/B giữa Baseline (Không HPA, 1 Pod) và Autoscale (Có HPA, 1->4 Pods).
Xuất ra:
  - comparison_report.md  (bảng tổng hợp Markdown)
  - comparison_summary.csv (bảng CSV so sánh chỉ số chính)
  - timeseries.csv         (chuỗi thời gian CPU/RAM/Pods theo từng snapshot)
"""

import csv
import json
import pathlib
import sys


def load_json(path: pathlib.Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu file kết quả: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_timeseries(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pct_change(base: float, curr: float, lower_is_better: bool = False) -> str:
    if base == 0:
        return "N/A"
    diff = ((curr - base) / base) * 100.0
    if lower_is_better:
        better = -diff
        sign = "+" if better > 0 else ""
        return f"{diff:+.1f}% (giảm {sign}{better:.1f}%)" if better > 0 else f"{diff:+.1f}%"
    return f"{diff:+.1f}%"


def summarize_k8s(rows: list[dict]) -> dict:
    if not rows:
        return {
            "start_ready_pods": 0,
            "peak_ready_pods": 0,
            "peak_total_pods": 0,
            "peak_hpa_cpu_pct": 0,
            "peak_cpu_m": 0,
            "avg_cpu_m": 0.0,
            "peak_mem_mi": 0,
            "time_to_scale_s": None,
        }

    ready_list = [int(r["ready_pods"]) for r in rows]
    total_list = [int(r["total_pods"]) for r in rows]
    cpu_list = [int(r["cpu_millicores"]) for r in rows]
    mem_list = [int(r["memory_mi"]) for r in rows]
    hpa_pct_list = [
        int(r["hpa_cpu_pct"]) for r in rows if r.get("hpa_cpu_pct", "").isdigit()
    ]
    scale_times = [int(r["t_sec"]) for r in rows if int(r["ready_pods"]) >= 2]

    return {
        "start_ready_pods": ready_list[0],
        "peak_ready_pods": max(ready_list),
        "peak_total_pods": max(total_list),
        "peak_hpa_cpu_pct": max(hpa_pct_list) if hpa_pct_list else 0,
        "peak_cpu_m": max(cpu_list),
        "avg_cpu_m": round(sum(cpu_list) / len(cpu_list), 1),
        "peak_mem_mi": max(mem_list),
        "time_to_scale_s": scale_times[0] if scale_times else None,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 summarize_hpa_benchmark.py <results_dir>")
        sys.exit(1)

    res_dir = pathlib.Path(sys.argv[1])
    base_client = load_json(res_dir / "baseline_client.json")
    hpa_client = load_json(res_dir / "hpa_client.json")

    base_ts = load_timeseries(res_dir / "baseline_k8s.csv")
    hpa_ts = load_timeseries(res_dir / "hpa_k8s.csv")
    base_k8s = summarize_k8s(base_ts)
    hpa_k8s = summarize_k8s(hpa_ts)

    rows = [
        ("Concurrency (luồng)", str(base_client["concurrency"]), str(hpa_client["concurrency"]), "Giống nhau"),
        ("Thời gian test (s)", f"{base_client['duration_sec']}", f"{hpa_client['duration_sec']}", "-"),
        ("Tổng request thành công", f"{base_client['ok_requests']}", f"{hpa_client['ok_requests']}", pct_change(base_client["ok_requests"], hpa_client["ok_requests"])),
        ("Throughput (RPS)", f"{base_client['rps']:.2f}", f"{hpa_client['rps']:.2f}", pct_change(base_client["rps"], hpa_client["rps"])),
        ("Tỷ lệ lỗi (%)", f"{base_client['error_rate_pct']:.2f}%", f"{hpa_client['error_rate_pct']:.2f}%", f"{hpa_client['error_rate_pct'] - base_client['error_rate_pct']:+.2f} pp"),
        ("Latency trung bình (ms)", f"{base_client['avg_ms']:.1f}", f"{hpa_client['avg_ms']:.1f}", pct_change(base_client["avg_ms"], hpa_client["avg_ms"], lower_is_better=True)),
        ("Latency P50 (ms)", f"{base_client['p50_ms']:.1f}", f"{hpa_client['p50_ms']:.1f}", pct_change(base_client["p50_ms"], hpa_client["p50_ms"], lower_is_better=True)),
        ("Latency P95 (ms)", f"{base_client['p95_ms']:.1f}", f"{hpa_client['p95_ms']:.1f}", pct_change(base_client["p95_ms"], hpa_client["p95_ms"], lower_is_better=True)),
        ("Latency P99 (ms)", f"{base_client['p99_ms']:.1f}", f"{hpa_client['p99_ms']:.1f}", pct_change(base_client["p99_ms"], hpa_client["p99_ms"], lower_is_better=True)),
        ("Số Pod Ready tối đa", f"{base_k8s['peak_ready_pods']}", f"{hpa_k8s['peak_ready_pods']}", f"+{hpa_k8s['peak_ready_pods'] - base_k8s['peak_ready_pods']} Pods"),
        ("Thời gian lên Pod #2 (s)", "N/A", f"{hpa_k8s['time_to_scale_s']}s" if hpa_k8s["time_to_scale_s"] is not None else "Chưa kịp scale", "-"),
        ("Tổng CPU đỉnh (millicores)", f"{base_k8s['peak_cpu_m']}m", f"{hpa_k8s['peak_cpu_m']}m", pct_change(base_k8s["peak_cpu_m"], hpa_k8s["peak_cpu_m"])),
        ("Tổng RAM đỉnh (MiB)", f"{base_k8s['peak_mem_mi']}Mi", f"{hpa_k8s['peak_mem_mi']}Mi", pct_change(base_k8s["peak_mem_mi"], hpa_k8s["peak_mem_mi"])),
    ]

    md_lines = [
        "# Báo cáo So sánh Hiệu năng: Không HPA vs Có HPA (Kubernetes Minikube)",
        "",
        "| Chỉ số (Metric) | Baseline (Không HPA, 1 Pod) | Autoscale (Có HPA, 1→4 Pods) | Chênh lệch (HPA vs Baseline) |",
        "|---|---:|---:|---:|",
    ]
    for metric, b_val, h_val, delta in rows:
        md_lines.append(f"| {metric} | {b_val} | {h_val} | {delta} |")

    md_lines.extend(
        [
            "",
            "## Chuỗi thời gian quá trình HPA Scale",
            "",
            "| Thời điểm (s) | Kịch bản | Pod Ready / Total | HPA CPU % | Tổng CPU cụm Triton | Tổng RAM cụm Triton |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for r in hpa_ts:
        pct = f"{r['hpa_cpu_pct']}%" if r.get("hpa_cpu_pct", "N/A") != "N/A" else "N/A"
        md_lines.append(
            f"| {r['t_sec']}s | {r['scenario']} | {r['ready_pods']}/{r['total_pods']} | "
            f"{pct} | {r['cpu_millicores']}m | {r['memory_mi']}Mi |"
        )

    report_text = "\n".join(md_lines) + "\n"
    (res_dir / "comparison_report.md").write_text(report_text, encoding="utf-8")

    with (res_dir / "comparison_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline_no_hpa", "with_hpa", "delta"])
        w.writerows(rows)

    all_ts = base_ts + hpa_ts
    if all_ts:
        with (res_dir / "timeseries.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_ts[0].keys()))
            w.writeheader()
            w.writerows(all_ts)

    print(report_text)
    print(f"Đã xuất báo cáo tại:\n  - {res_dir / 'comparison_report.md'}\n  - {res_dir / 'comparison_summary.csv'}\n  - {res_dir / 'timeseries.csv'}")


if __name__ == "__main__":
    main()
