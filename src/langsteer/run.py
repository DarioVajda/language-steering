"""Run a command of a study for one or more models, on as many GPUs as given: the one entry point of the experiments.

    python -m langsteer.run [--models M ...] [--gpus N] [--workers-per-gpu W] [--helper] <module> [arguments]

runs `python -m langsteer.<module> [arguments]` (e.g. `mgsm.steering work`; a module of the methods' packages,
pols.*, recover.* or lape.*, is run as it is named) for the models, in N x W worker processes, W per GPU (GPU g in
CUDA_VISIBLE_DEVICES), each with LANGSTEER_MODEL set to the model. A worker goes through the models in the order
given, and after doing any work starts again from the first, so the models listed first get the GPUs first. It
reads the command's exit code (see langsteer.pipeline):
  0  the model has nothing left for this worker: it moves on, and leaves once no model has anything left
  2  it did some work                      3  work is pending elsewhere: the worker tries the other models, then waits
  anything else  a failure: reported, the worker gives up on that model, and run exits 1 at the end
A command that is not a study's `work` (an analysis, a table) exits 0 at once, so it runs once per model and
worker: give such commands one worker (the default).

The workers of any number of runs of the same command share its tasks through claim files: to add GPUs on another
machine (or in another job), run the same command there with --helper, which makes its workers leave once nothing
more can come their way instead of waiting for the end of the study. Each line of a worker's output is prefixed
with its GPU and model.

--models defaults to the four models of the paper. Commands that take no model (langsteer.data, langsteer.paper.*,
and the checks over all models: analysis.check_instructions, analysis.sensitivity, analysis.switch_check) are run
directly, e.g. python -m langsteer.paper.per_pair.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

from langsteer.models import MODELS

PAPER_ORDER = ("llama-3.1-8b", "qwen3-8b", "gemma3-12b", "qwen3-32b")
METHODS = ("pols", "recover", "lape")  # packages whose modules are run as they are named


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return max(1, len(out.splitlines()))
    except (OSError, subprocess.CalledProcessError):
        return 1


def run(cmd, gpu, model, helper, lock):
    env = dict(os.environ, LANGSTEER_MODEL=model, LANGSTEER_HELPER="1" if helper else "0",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    module = cmd[0] if cmd[0].split(".")[0] in METHODS else f"langsteer.{cmd[0]}"
    p = subprocess.Popen([sys.executable, "-m", module, *cmd[1:]], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    tag = f"[{'' if gpu is None else f'gpu {gpu} '}{model}]"
    for line in p.stdout:
        with lock:
            print(f"{tag} {line}", end="", flush=True)
    return p.wait()


def worker(cmd, gpu, models, helper, poll, lock, failed):
    finished = set()
    while len(finished) < len(models):
        progress = False
        for m in models:
            if m in finished:
                continue
            rc = run(cmd, gpu, m, helper, lock)
            if rc == 0:
                finished.add(m)
            elif rc == 2:
                progress = True
                break  # back to the first model
            elif rc != 3:
                with lock:
                    print(f"[{m}] {' '.join(cmd)} failed (exit {rc})", flush=True)
                failed.add(m)
                finished.add(m)
        if not progress and len(finished) < len(models):
            time.sleep(poll)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=list(PAPER_ORDER), choices=list(MODELS), metavar="MODEL")
    ap.add_argument("--gpus", default="1", help="the number of GPUs to use, or 'all' (default 1)")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--helper", action="store_true", help="leave once nothing more can come this run's way")
    ap.add_argument("--poll", type=int, default=60, help="seconds to wait when work is pending elsewhere")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="<module> [arguments], e.g. mgsm.steering work")
    a = ap.parse_args()
    if not a.command:
        ap.error("no command")
    gpus = gpu_count() if a.gpus == "all" else int(a.gpus)
    lock, failed = threading.Lock(), set()
    slots = [g for g in range(gpus) for _ in range(a.workers_per_gpu)]
    threads = [threading.Thread(target=worker, args=(a.command, g, a.models, a.helper, a.poll, lock, failed))
               for g in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
