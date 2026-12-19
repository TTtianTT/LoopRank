"""Install the official lm-evaluation-harness into a SEPARATE directory (.venv-lmeval/site) for the Stage 13
HellaSwag scoring cross-check. Never touches .venv or the base environment.

The base interpreter has no ensurepip, so no venv: the base env's pip installs into a --target directory with
--no-deps, one package at a time, adding exactly the modules that the harness import path reports missing.
Compute nodes have no network: wheels / sdists were downloaded beforehand on the login node into
.venv-lmeval/wheels (`pip download --no-deps`, network I/O only) and are installed here with --no-index. torch,
transformers, datasets, accelerate, numpy, tokenizers ... therefore always come from the base environment (the
check script prepends .venv-lmeval/site to sys.path; nothing else changes). CPU job:

  scripts/slurm/submit_v2.sh --cpu --name lmeval-setup --time 00:20:00 -- scripts/v2_lmeval_setup.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_PY = "/dataset1/zailong/envs/peft-sft-lab/bin/python"
SITE = ROOT / ".venv-lmeval" / "site"
WHEELS = ROOT / ".venv-lmeval" / "wheels"
VERSION = "0.4.13"   # 0.4.8 imports every model module eagerly and fails on transformers 4.54 (AutoModelForVision2Seq)
NEVER = {"torch", "transformers", "datasets", "accelerate", "numpy", "tokenizers", "safetensors", "huggingface_hub", "peft"}
PIPNAME = {"sqlitedict": "sqlitedict", "pytablewriter": "pytablewriter", "evaluate": "evaluate", "sacrebleu": "sacrebleu",
           "rouge_score": "rouge-score", "more_itertools": "more-itertools", "jsonlines": "jsonlines",
           "word2number": "word2number", "zstandard": "zstandard", "tqdm_multiprocess": "tqdm-multiprocess",
           "dill": "dill", "numexpr": "numexpr", "pybind11": "pybind11", "sklearn": "scikit-learn", "nltk": "nltk",
           "absl": "absl-py", "portalocker": "portalocker", "tabulate": "tabulate", "colorama": "colorama", "lxml": "lxml",
           "dataproperty": "DataProperty", "mbstrdecoder": "mbstrdecoder", "pathvalidate": "pathvalidate",
           "tabledata": "tabledata", "tcolorpy": "tcolorpy", "typepy": "typepy", "chardet": "chardet",
           "dateutil": "python-dateutil", "pytz": "pytz", "regex": "regex", "xxhash": "xxhash", "multiprocess": "multiprocess",
           "fsspec": "fsspec", "jinja2": "Jinja2", "markupsafe": "MarkupSafe", "yaml": "PyYAML", "packaging": "packaging"}
CHECK = ("import sys; sys.path.insert(0, %r); import lm_eval; from lm_eval.models.huggingface import HFLM; "
         "from lm_eval.api.instance import Instance; from lm_eval.tasks.hellaswag import utils as U; "
         "import torch, transformers; print('OK', lm_eval.__version__ if hasattr(lm_eval, '__version__') else '?', "
         "torch.__file__, transformers.__file__)") % str(SITE)


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    return r


def pip(pkg):
    return run([BASE_PY, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "--no-index",
                "--no-build-isolation", "--find-links", WHEELS, "--target", SITE, pkg]).returncode


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    log = {"version_requested": VERSION, "installed": [], "failed": []}
    rc = pip(f"lm-eval=={VERSION}")
    log["lm_eval_pip_rc"] = rc
    if rc == 0:
        for _ in range(40):
            r = run([BASE_PY, "-c", CHECK])
            if r.returncode == 0:
                log["check"] = r.stdout.strip()
                break
            err = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
            if "No module named" not in err:
                log["check_error"] = err
                break
            mod = err.split("No module named")[1].strip().strip("'\"").split(".")[0]
            if mod in NEVER or mod not in PIPNAME or PIPNAME[mod] in log["installed"]:
                log["check_error"] = err
                break
            if pip(PIPNAME[mod]) == 0:
                log["installed"].append(PIPNAME[mod])
            else:
                log["failed"].append(PIPNAME[mod])
                log["check_error"] = err
                break
    out = ROOT / "results" / "pilot_v2" / "hs_diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "lmeval_setup.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log))
    sys.exit(0)


if __name__ == "__main__":
    main()
