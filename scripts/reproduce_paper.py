"""One command: regenerate every table/figure of the results section from the values reported in the paper."""
import subprocess, sys
import _path
sys.exit(subprocess.call([sys.executable, str(_path.ROOT / "scripts/make_results.py"), "--source", "paper"]))
