import argparse
import csv
import queue
import statistics
import subprocess
import threading
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
TRACES_DIR = BASE_DIR / "traces"
IMAGES_DIR = BASE_DIR / "images"
DEFAULT_CSV = BASE_DIR / "metrics.csv"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_trace(
    workload: list[str],
    images_cache: dict[str, bytes],
    url: str,
    concurrency: int,
    timeout: float,
):
    q: queue.Queue[str | None] = queue.Queue()
    for name in workload:
        q.put(name)
    for _ in range(concurrency):
        q.put(None)

    latencies_ms: list[float] = []
    counts = {"ok": 0, "503": 0, "504": 0, "other": 0}
    lock = threading.Lock()

    def worker():
        session = requests.Session()
        local_lat: list[float] = []
        local_counts = {"ok": 0, "503": 0, "504": 0, "other": 0}
        try:
            while True:
                name = q.get()
                if name is None:
                    break
                t0 = time.perf_counter()
                try:
                    resp = session.post(
                        url,
                        files={"file": (name, images_cache[name], "image/jpeg")},
                        timeout=timeout,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    local_lat.append(dt_ms)
                    if resp.status_code == 200:
                        local_counts["ok"] += 1
                    elif resp.status_code == 503:
                        local_counts["503"] += 1
                    elif resp.status_code == 504:
                        local_counts["504"] += 1
                    else:
                        local_counts["other"] += 1
                except requests.RequestException:
                    local_lat.append((time.perf_counter() - t0) * 1000.0)
                    local_counts["other"] += 1
        finally:
            session.close()
            with lock:
                latencies_ms.extend(local_lat)
                for k in counts:
                    counts[k] += local_counts[k]

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start

    throughput = counts["ok"] / elapsed if elapsed > 0 else 0.0
    lat_mean = statistics.mean(latencies_ms) if latencies_ms else 0.0
    lat_p50 = percentile(latencies_ms, 50)
    lat_p95 = percentile(latencies_ms, 95)
    lat_p99 = percentile(latencies_ms, 99)

    return elapsed, throughput, counts, lat_mean, lat_p50, lat_p95, lat_p99


def main():
    parser = argparse.ArgumentParser(description="Extractor simple de trazas HTTP")
    parser.add_argument("-t", "--traza", default="trace_100.txt", help="Archivo de traza")
    parser.add_argument("-k", "--concurrencia", type=int, default=1, help="Hilos concurrentes")
    parser.add_argument("-r", "--rep", type=int, default=1, help="Repeticiones")
    parser.add_argument("--url", default="http://localhost:8081/upload", help="URL destino")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout por petición (s)")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV de salida")
    parser.add_argument(
        "--restart-cache",
        action="store_true",
        help="Reinicia el contenedor cache antes de cada repetición",
    )
    args = parser.parse_args()

    trace_path = Path(args.traza)
    if not trace_path.exists() and not trace_path.is_absolute():
        trace_path = TRACES_DIR / trace_path
    if not trace_path.exists():
        raise SystemExit(f"No se encontró la traza: {trace_path}")

    workload = [line.strip() for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    images_cache = {name: (IMAGES_DIR / name).read_bytes() for name in set(workload)}

    results = []
    for rep in range(1, args.rep + 1):
        if args.restart_cache:
            subprocess.run(["docker", "compose", "restart", "cache"], cwd=BASE_DIR.parent, check=True)
            health_url = args.url.rsplit("/", 1)[0] + "/health"
            for _ in range(30):
                try:
                    if requests.get(health_url, timeout=1.0).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)

        res = run_trace(workload, images_cache, args.url, args.concurrencia, args.timeout)
        elapsed, throughput, counts, lat_mean, lat_p50, lat_p95, lat_p99 = res
        results.append(res)
        print(
            f"[Rep {rep}/{args.rep}] carga={len(workload)} k={args.concurrencia} | "
            f"tiempo={elapsed:.3f}s | throughput={throughput:.2f} req/s | "
            f"ok={counts['ok']} 503={counts['503']} 504={counts['504']} err={counts['other']} | "
            f"lat(ms) mean={lat_mean:.1f} p50={lat_p50:.1f} p95={lat_p95:.1f} p99={lat_p99:.1f}"
        )

    elapsed_vals = [r[0] for r in results]
    tput_vals = [r[1] for r in results]
    p95_vals = [r[5] for r in results]
    ok_mean = statistics.mean(r[2]["ok"] for r in results)
    err503_mean = statistics.mean(r[2]["503"] for r in results)
    err504_mean = statistics.mean(r[2]["504"] for r in results)
    other_mean = statistics.mean(r[2]["other"] for r in results)

    elapsed_sd = statistics.stdev(elapsed_vals) if len(elapsed_vals) > 1 else 0.0
    tput_sd = statistics.stdev(tput_vals) if len(tput_vals) > 1 else 0.0

    print(
        f"\n[Resumen] traza={trace_path.name} k={args.concurrencia} reps={args.rep} | "
        f"tiempo={statistics.mean(elapsed_vals):.3f}±{elapsed_sd:.3f}s | "
        f"throughput={statistics.mean(tput_vals):.2f}±{tput_sd:.2f} req/s | "
        f"p95={statistics.mean(p95_vals):.1f}ms"
    )

    header = [
        "traza", "carga", "concurrencia", "repeticiones",
        "elapsed_promedio", "elapsed_mediana", "elapsed_desviacion",
        "throughput_promedio", "throughput_mediana", "throughput_desviacion",
        "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
        "ok_promedio", "err_503_promedio", "err_504_promedio", "other_err_promedio",
    ]
    row = [
        trace_path.name, len(workload), args.concurrencia, args.rep,
        f"{statistics.mean(elapsed_vals):.4f}", f"{statistics.median(elapsed_vals):.4f}", f"{elapsed_sd:.4f}",
        f"{statistics.mean(tput_vals):.4f}", f"{statistics.median(tput_vals):.4f}", f"{tput_sd:.4f}",
        f"{statistics.mean(r[3] for r in results):.2f}",
        f"{statistics.mean(r[4] for r in results):.2f}",
        f"{statistics.mean(p95_vals):.2f}",
        f"{statistics.mean(r[6] for r in results):.2f}",
        f"{ok_mean:.2f}", f"{err503_mean:.2f}", f"{err504_mean:.2f}", f"{other_mean:.2f}",
    ]

    write_header = not args.csv.exists() or args.csv.stat().st_size == 0
    with args.csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)
    print(f"[Resumen] Guardado en {args.csv}")


if __name__ == "__main__":
    main()
