"""Run the matched 5% study with the unmodified paired training implementation.

Run once per seed in the original KBS environment. No test evaluation here.
"""
from pathlib import Path
from functools import partial
import argparse
import json
import os
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
RUNS = ROOT / "runs"
STUDY = RUNS / "phase4_kbs_controls"


def compare(original, control):
    changed = {k for k in set(original) | set(control) if original.get(k) != control.get(k)}
    if changed != {"output_dir", "lambda_g"} or original["lambda_g"] != 1 or control["lambda_g"] != 0:
        raise ValueError("Unexpected configuration difference: " + str(changed))


class Recovery:
    """A local atomic snapshot, independent of final checkpoint selection."""

    def __init__(self, directory, interval=80):
        self.path = directory/"pending_state.pt"
        self.interval = interval
        self.elapsed = 0.
        self.update = 0

    def save(self, update, config, model, optimizer, scheduler, history, batches, elapsed, device):
        if update % self.interval:
            return
        import numpy as np
        import torch
        from src.train import atomic_write
        npstate = np.random.get_state()
        payload = dict(config=config, update=update, elapsed=elapsed, history=history,
                       batches=[torch.stack(x).cpu() if x else torch.empty(0)
                                for x in batches[:3]], clamped=batches[-1],
                       model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), python=random.getstate(),
                       numpy=(npstate[0], npstate[1].tolist(), *npstate[2:]),
                       cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
        atomic_write(self.path, lambda f: torch.save(payload, f), binary=True)
        print(f"Saved recovery state after update {update}", flush=True)

    def restore(self, config, model, optimizer, scheduler, device, epoch_length):
        if not self.path.exists():
            return 0, [], None
        import numpy as np
        import torch
        state = torch.load(self.path, map_location='cpu', weights_only=True, mmap=True)
        if state['config'] != config:
            raise ValueError("Recovery state does not match this run")
        self.update = state['update']
        self.elapsed = state['elapsed']
        epochs, length = divmod(self.update, epoch_length)
        assert len(state['history']) == epochs and 0 < length < epoch_length
        sizes = [length * config["grad_accum"], length, 0] if "replay_sha256" in config else [length]*3
        assert [len(x) for x in state['batches']] == sizes
        records = tuple(list(x.to(device).unbind()) for x in state['batches']) + (state['clamped'],)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        assert scheduler.last_epoch == self.update
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['cpu_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(state['gpu_rng'],device)
        print(f"Restored state after update {self.update}", flush=True)
        return self.update, state['history'], records


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("seed", type=int, choices=(1337, 2027))
    seed = opts.parse_args().seed
    plan = json.loads((STUDY/"plan.json").read_text())["ablation"]
    base = RUNS / plan["base"].format(seed=seed)
    cfg = json.loads((base/"config.json").read_text())
    out = STUDY/"ablation"/f"s{seed}"
    if (out/"metrics.json").exists():
        compare(cfg, json.loads((out/"config.json").read_text()))
        assert (out/"best.pt").is_file() and json.loads((out/"metrics.json").read_text())["updates"] == 724
        print("Previously completed", out)
        return
    from scripts.run import main as trainer
    import torch
    from src import train
    recovery = Recovery(out)
    train.fit_model = partial(train.fit_model, paired_recovery=recovery)
    start = time.monotonic()
    call = train.paired_step
    steps = 0
    # Observe progress without changing seeds, data streams, gradients or optimizer.
    def progress(*args, **kwargs):
        nonlocal steps
        if steps == 0:
            compare(cfg, json.loads((out/"config.json").read_text()))
            steps = recovery.update
        result = call(*args, **kwargs)
        steps += 1
        if steps in (1, 5, 724) or steps % 20 == 0:
            torch.cuda.synchronize()
            print(f"s{seed} paired step {steps}/724 | {time.monotonic()-start:.1f}s | "
                  f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
        return result
    train.paired_step = progress
    sys.argv = ["scripts/run.py", "train", "--variant", "soft_atgl_paired",
                "--dev-track", "audit_split_dev", "--budget", "0.05",
                "--seed", str(seed), "--audit-seed", str(seed), "--model-tag", "roberta-large",
                "--model-name-or-path", str(ROOT/"weights/roberta-large"), "--device", "cuda",
                "--encoder-lr", "3e-5", "--head-lr", "1e-4", "--warmup-ratio", "0.06",
                "--weight-decay", "0.01", "--grad-clip", "1.0", "--grad-accum", "8",
                "--grad-checkpointing", "--bf16", "--atgl-alpha", "8.0",
                "--lambda-g", "0.0", "--no-bounded-margin", "--max-updates", "724",
                "--init-checkpoint", str(base.parent/"atlop_orig/warm_start.pt"),
                "--imputer-dir", str(RUNS/f"audit_imputer/roberta-large_s{seed}/audit_split_dev_b0.05_a{seed}"),
                "--output-dir", str(out), "--select-last", "--defer-eval"]
    trainer()
    compare(cfg, json.loads((out/"config.json").read_text()))
    assert steps == 724 and (out/"best.pt").is_file()
    recovery.path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
