"""Load joblib/pickle files that were written before the repo reorganisation (git tag `before-reorg`).

Back then the scripts lived in src/ and src/models/ and imported each other as top-level modules, so a
pickled model refers to classes and functions by names like `pca_block.PCAFeatures`. Those modules now live
in pipeline/data_prep/ and pipeline/benchmark_m5/. `load()` is joblib.load with one change: when the pickle asks
for a class in an OLD top-level module name, it is looked up in the module's NEW path instead.

  - every old name maps to exactly one new module (OLD_TO_NEW, built from the tag, see --verify);
  - a name that was ambiguous at the tag (`config` was both src/config.py and src/models/config.py) is never
    guessed: AmbiguousOldModule is raised;
  - any other module name (sklearn, numpy, xgboost, pipeline.*) is looked up as usual.

Use it only for files written by the old code. Everything this project writes now is dumped from the loaded
objects, so it pickles with the new paths and loads with a plain joblib.load (check_app_files.py does that).

Verify the embedded map against the tag (needs the tag in the local git repo), from the repo root:
  python -m pipeline.benchmark_m5.compat_load --verify [TAG]        # default tag: before-reorg
"""
import argparse
import contextlib
import subprocess
import sys
import importlib
import joblib
from joblib.numpy_pickle import NumpyUnpickler

# old top-level module name -> new module (src/<m>.py -> pipeline/data_prep/<m>.py,
#                                          src/models/<m>.py -> pipeline/benchmark_m5/<m>.py)
OLD_TO_NEW = {
    "baselines": "pipeline.data_prep.baselines",
    "download": "pipeline.data_prep.download",
    "features": "pipeline.data_prep.features",
    "metrics": "pipeline.data_prep.metrics",
    "prepare": "pipeline.data_prep.prepare",
    "split": "pipeline.data_prep.split",
    "check_env": "pipeline.benchmark_m5.check_env",
    "pca_block": "pipeline.benchmark_m5.pca_block",
    "pca_scree": "pipeline.benchmark_m5.pca_scree",
    "registry": "pipeline.benchmark_m5.registry",
    "stock_kscan": "pipeline.benchmark_m5.stock_kscan",
    "stock_quantile": "pipeline.benchmark_m5.stock_quantile",
    "train": "pipeline.benchmark_m5.train",
}
# old name -> the old files that shared it
AMBIGUOUS = {"config": ["src/config.py", "src/models/config.py"]}
OLD_NAMES = set(OLD_TO_NEW) | set(AMBIGUOUS)


class AmbiguousOldModule(ImportError):
    pass


def remap(module, seen=None):
    """New module name for an old one; any other name is returned unchanged."""
    if module in AMBIGUOUS:
        raise AmbiguousOldModule(
            f"the pickle refers to the old top-level module '{module}', which was ambiguous before the reorg "
            f"({' and '.join(AMBIGUOUS[module])}); refusing to guess which one it meant")
    new = OLD_TO_NEW.get(module)
    if new is None:
        return module
    if seen is not None:
        seen.add(module)
    return new


@contextlib.contextmanager
def _class_lookup(transform):
    """Within the block, every unpickling by joblib asks transform(module) for the module to search."""
    cls = NumpyUnpickler
    own = "find_class" in cls.__dict__
    orig = cls.find_class

    def find_class(self, module, name):
        return orig(self, transform(module), name)

    cls.find_class = find_class
    try:
        yield
    finally:
        if own:
            cls.find_class = orig
        else:
            del cls.find_class


def load(path, seen=None):
    """joblib.load with old module names mapped to their new paths. `seen` (a set) collects the old names used."""
    with _class_lookup(lambda m: remap(m, seen)):
        return joblib.load(path)


def modules_referenced(path):
    """Module names a pickle asks for (a plain joblib.load, nothing mapped). Stops at the first failure:
    an unresolvable old name is itself recorded before the error."""
    names = set()

    def record(m):
        names.add(m)
        return m

    with _class_lookup(record):
        try:
            joblib.load(path)
        except Exception:
            pass
    return names


# ---------- verification against the tag ----------
def derive_from_tag(tag="before-reorg"):
    """(map, ambiguous) built from the git tag: old top-level names = the .py files directly in src/ and
    src/models/ (both were on sys.path); the new module = where git's rename detection says the file went."""
    def git(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"git {' '.join(a)} failed: {r.stderr.strip()}")
        return r.stdout
    old_files = [f for f in git("ls-tree", "-r", "--name-only", tag).split() if f.endswith(".py")
                 and f.rsplit("/", 1)[0] in ("src", "src/models")]
    by_stem = {}
    for f in old_files:
        by_stem.setdefault(f.rsplit("/", 1)[1][:-3], []).append(f)
    moved = {}
    for line in git("diff", "-M", "--name-status", tag, "HEAD").splitlines():
        parts = line.split("\t")
        if parts[0].startswith("R") and parts[1].endswith(".py"):
            moved[parts[1]] = parts[2]
    derived, ambiguous = {}, {}
    for stem, files in sorted(by_stem.items()):
        if len(files) > 1:
            ambiguous[stem] = sorted(files)
            continue
        if files[0] not in moved:
            raise SystemExit(f"{files[0]} (old module '{stem}') has no rename target in HEAD")
        derived[stem] = moved[files[0]][:-3].replace("/", ".")
    return derived, ambiguous


def verify(tag):
    derived, ambiguous = derive_from_tag(tag)
    ok = True
    for stem in sorted(set(derived) | set(OLD_TO_NEW)):
        a, b = OLD_TO_NEW.get(stem), derived.get(stem)
        flag = "ok" if a == b else "MISMATCH"
        ok &= a == b
        print(f"  {flag:8s} {stem:16s} -> {a}   (tag: {b})")
        if b:
            try:
                importlib.import_module(b)
            except Exception as e:
                ok = False
                print(f"           cannot import {b}: {e}")
    for stem in sorted(set(ambiguous) | set(AMBIGUOUS)):
        same = sorted(AMBIGUOUS.get(stem, [])) == ambiguous.get(stem)
        ok &= same
        print(f"  {'ok' if same else 'MISMATCH':8s} {stem:16s} ambiguous: {', '.join(ambiguous.get(stem, []))}")
    print("map matches the tag" if ok else "MAP DOES NOT MATCH THE TAG")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compat loader for pickles made before the reorg.")
    ap.add_argument("--verify", nargs="?", const="before-reorg", metavar="TAG",
                    help="check the embedded old->new module map against a git tag (default before-reorg)")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.verify) else 1)
    ap.print_help()
