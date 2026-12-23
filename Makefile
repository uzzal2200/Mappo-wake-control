PY ?= python
.PHONY: install paper smoke quick test clean
install:  ; $(PY) -m pip install -r requirements.txt
paper:    ; $(PY) scripts/reproduce_paper.py                                   # tables/figures from the reported numbers (seconds)
smoke:    ; $(PY) scripts/run_experiments.py --preset smoke --experiments main ablation sensitivity scalability --methods ippo mappo && $(PY) scripts/make_results.py --source run --run-dir results/run_smoke
quick:    ; $(PY) scripts/run_experiments.py --preset quick --experiments main ablation sensitivity scalability && $(PY) scripts/make_results.py --source run --run-dir results/run_quick
test:     ; $(PY) -m pytest -q tests
clean:    ; rm -rf results/run_* results/single
