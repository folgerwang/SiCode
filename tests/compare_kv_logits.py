"""Compare full next-token distributions on identical teacher-forced continuations (one fresh process per format)."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

def compare(reference, actual, targets):
    divergences, losses, agreements = [], [], []
    for ref_row, row, target in zip(reference, actual, targets):
        ref, cur = ref_row.astype(np.float64), row.astype(np.float64)
        if not np.isfinite(ref).all() or not np.isfinite(cur).all():
            raise ValueError("nonfinite logits")
        ref -= ref.max()
        cur -= cur.max()
        ref -= np.log(np.exp(ref).sum())
        cur -= np.log(np.exp(cur).sum())
        divergences.append((np.exp(ref) * (ref - cur)).sum())
        losses.append(ref[target] - cur[target])
        agreements.append(ref.argmax() == cur.argmax())
    return divergences, losses, agreements

def summary(case, bits, metrics):
    kl, loss, same = metrics
    print(f"{case:24} INT{bits}: {len(kl)} positions, KL mean {np.mean(kl):.5f}, p95 {np.percentile(kl,95):.5f}, "
          f"top-1 {sum(same)}/{len(same)}, target NLL delta {np.mean(loss):+.5f} nats", flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--case", nargs=2, action="append", required=True, metavar=("IDS", "TAIL"))
    ap.add_argument("--expert-cache", type=int, default=19456, help="expert cache in MiB")
    args = ap.parse_args()
    totals = {bits: [[], [], []] for bits in (8, 4)}
    for source, count in args.case:
        path, tail = Path(source), int(count)
        ids = [int(t) for t in path.read_text().replace(",", " ").split()]
        if not 0 < tail < len(ids):
            raise ValueError("each tail must have a preceding prompt")
        with tempfile.TemporaryDirectory() as tmp:
            token_file = Path(tmp) / "ids.csv"
            token_file.write_text(",".join(map(str, ids)))
            for bits in (16, 8, 4):
                dst = Path(tmp) / f"logits-{bits}"
                env = dict(os.environ, QW_KV_BITS=str(bits), QW_KV_PAGED="1", QW_TAIL_SKIP="0")
                cmd = [args.exe.resolve(), "--model", args.model, "--backend", "vulkan", "--no-stats", "--draft", "0",
                       "--expert-cache", str(args.expert_cache), "--eval", f"@{token_file}", "--eval-split", str(tail),
                       "--eval-logits", dst]
                subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
                logits = np.memmap(dst, mode="r", dtype=np.float32).reshape(tail, -1)
                if bits == 16:
                    reference = logits
                else:
                    if logits.shape != reference.shape:
                        raise ValueError("vocabulary size changed")
                    metrics = compare(reference, logits, ids[-tail:])
                    summary(path.stem, bits, metrics)
                    for accumulator, samples in zip(totals[bits], metrics):
                        accumulator.extend(samples)
                del logits
            del reference
    for bits, metrics in totals.items():
        summary("all cases", bits, metrics)

if __name__ == "__main__":
    main()
