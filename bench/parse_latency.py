"""Prints bench/run_latency.sh's latency.jsonl as a Markdown table (median / p90 ms per strip, per variant and shape)."""
import json
import sys


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if r.get("kind") == "latency"]
    print("| variant | shape | NPU call, median ms | p90 ms | with quantise/dequantise, median ms | create ms | ok |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r.get('variant', '?')} | {r.get('shape', '?')} | {r.get('run_ms_median', '-')} | {r.get('run_ms_p90', '-')} "
              f"| {r.get('with_io_ms_median', '-')} | {r.get('create_ms', '-')} | {'yes' if r.get('ok') else r.get('error', 'no')} |")


if __name__ == "__main__":
    main(sys.argv[1])
