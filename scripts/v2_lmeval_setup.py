"""Install the official lm-evaluation-harness into a SEPARATE venv (.venv-lmeval) for the Stage 13 HellaSwag
scoring cross-check. Never touches .venv or the base environment: the new venv sees the base env's packages through
--system-site-packages, and torch / transformers / datasets / accelerate / numpy / tokenizers are pinned to the
installed versions with a constraints file, so pip cannot replace them. CPU job:

  scripts/slurm/submit_v2.sh --cpu --name lmeval-setup --time 00:20:00 -- scripts/v2_lmeval_setup.py
"""
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_PY = "/dataset1/zailong/envs/peft-sft-lab/bin/python"
VENV = ROOT / ".venv-lmeval"
PIN = ["torch", "transformers", "datasets", "accelerate", "numpy", "tokenizers", "peft", "safetensors", "huggingface-hub"]
VERSION = "0.4.8"


def sh(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
    return r.returncode


def main():
    out = {"version_requested": VERSION}
    if not VENV.exists():
        out["venv_rc"] = sh([BASE_PY, "-m", "venv", "--system-site-packages", VENV])
    cons = VENV / "constraints.txt"
    lines = []
    for p in PIN:
        try:
            lines.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            pass
    cons.write_text("\n".join(lines) + "\n")
    out["constraints"] = lines
    out["pip_rc"] = sh([VENV / "bin" / "python", "-m", "pip", "install", "--disable-pip-version-check",
                        f"lm-eval=={VERSION}", "-c", cons])
    out["import_rc"] = sh([VENV / "bin" / "python", "-c",
                           "import lm_eval, torch, transformers; from lm_eval.models.huggingface import HFLM; "
                           "from lm_eval.tasks.hellaswag.utils import preprocess, process_docs; "
                           "print('lm_eval', lm_eval.__version__, 'torch', torch.__version__, 'tf', transformers.__version__)"])
    (ROOT / "results" / "pilot_v2" / "hs_diag").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "pilot_v2" / "hs_diag" / "lmeval_setup.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    sys.exit(0)


if __name__ == "__main__":
    main()
