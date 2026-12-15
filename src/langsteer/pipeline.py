"""The task engine every study runs on: stages of tasks, shared by any number of workers through claim files.

A study is a list of stages (dev grid, selection, test, analysis, ...), each a list of tasks; a task writes one
output file, and is done when that file exists. The tasks of a stage are known once the stages before it are done (a
selection decides what a test runs), so a worker works on the first stage that is not done. A stage with `until` is
done once that file exists: a dev grid is skipped when its choice is already made (as for the shipped MGSM settings):

    work(stages, claims, prepare)

takes its free tasks one by one, each under an exclusive claim (a file under claims/, created atomically and kept
fresh by a heartbeat while the task runs), until there are none. A claim that has not been refreshed for STALE seconds
is a dead worker's, and is taken over. Any number of workers, in any number of jobs on any machines that share the
file system, can run the same study at once: they share its tasks, and a task's output does not depend on which
worker ran it. langsteer.run starts the workers (one per GPU, or more) and passes them the models one by one.

work returns, as the exit code of a study's `work` command:
  0  nothing is left for this worker: the study is done or, for a helper (langsteer.run --helper), nothing more can
     come its way (every task left is taken, and no stage after it needs a GPU)
  2  it did some work (langsteer.run then starts again from its first model)
  3  work is pending elsewhere (tasks held by other workers, or a stage waiting for them)
"""
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable

STALE = 15 * 60  # seconds: a claim not refreshed for this long is a dead worker's
DONE, PROGRESS, PENDING = 0, 2, 3


def helper():
    """Whether this worker is a helper (langsteer.run --helper, which sets LANGSTEER_HELPER=1)."""
    return os.environ.get("LANGSTEER_HELPER") == "1"


@dataclass
class Task:
    name: str  # unique within the study; the name of its claim file
    output: object  # a Path: the task is done when it exists
    run: Callable[[], None]  # writes output (atomically: see write_json, write_jsonl, save_torch); None: the output
    # is another study's, waited for (e.g. the LAPE neurons, lape.identify)
    gpu: bool = True  # whether it needs the model (prepare is called before it is claimed)


@dataclass
class Stage:
    name: str
    tasks: Callable[[], list]  # [Task], called once the stages before are done
    gpu: bool = True  # whether its tasks need a GPU (for when a helper can leave)
    until: object = None  # a Path: once it exists, the stage is not needed (a dev grid once its choice is made)


class Claim:
    """An exclusive claim on a task, kept fresh by a heartbeat thread while held."""

    def __init__(self, path):
        self.path, self.stop = path, threading.Event()

    def take(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > STALE:
            try:  # a dead worker's claim: whoever renames it first takes the task over
                self.path.rename(self.path.with_name(f"{self.path.name}.stale.{uuid.uuid4().hex[:8]}"))
            except FileNotFoundError:
                return False
            print(f"taking over the stale claim {self.path.name}", flush=True)
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return False
        threading.Thread(target=self._beat, daemon=True).start()
        return True

    def running(self):
        return self.path.exists() and time.time() - self.path.stat().st_mtime <= STALE

    def _beat(self):
        while not self.stop.wait(60):
            self.path.touch()

    def release(self):
        self.stop.set()


def scan(stages, claims):
    """(free tasks, whether every stage is done, whether a later stage needs a GPU): the tasks of the first stage that
    is not done whose output does not exist and whose claim is not held."""
    for k, stage in enumerate(stages):
        if stage.until is not None and stage.until.exists():
            continue
        tasks = stage.tasks()
        todo = [t for t in tasks if not t.output.exists()]
        if todo:
            free = [t for t in todo if t.run and not Claim(claims / t.name.replace("/", "_")).running()]
            return free, False, any(s.gpu for s in stages[k + 1:])
    return [], True, False


def work(stages, claims, prepare=None):
    """Run the free tasks of the stages (see the module docstring); prepare() is called before a GPU task is claimed
    (loading a model can take minutes, during which the task stays free for others)."""
    did = False
    while True:
        free, done, later_gpu = scan(stages, claims)
        if not free:
            break
        t = free[0]
        if t.gpu and prepare:
            prepare()
        c = Claim(claims / t.name.replace("/", "_"))
        if t.output.exists() or not c.take():
            time.sleep(1)  # someone else took it; look again
            continue
        try:
            if not t.output.exists():
                t0 = time.time()
                t.run()
                print(f"{t.name}: done ({time.time() - t0:.0f} s)", flush=True)
            did = True
        finally:
            c.release()
    if did:
        return PROGRESS
    free, done, later_gpu = scan(stages, claims)
    if done or (helper() and not free and not later_gpu):
        return DONE
    return PENDING


def wait(stages, claims, prepare=None, poll=60):
    """Work until every stage is done (a main worker that must not leave before the end)."""
    while (rc := work(stages, claims, prepare)) != DONE:
        if rc == PENDING:
            time.sleep(poll)


# ---------------------------------------------------------------- atomic writes
def _tmp(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def write_jsonl(path, rows):
    tmp = _tmp(path)
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


def write_json(path, obj, indent=1):
    tmp = _tmp(path)
    tmp.write_text(json.dumps(obj, indent=indent) + "\n")
    tmp.rename(path)


def save_torch(path, obj):
    import torch
    tmp = _tmp(path)
    torch.save(obj, tmp)
    tmp.rename(path)


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]
