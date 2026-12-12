PY ?= python3
.PHONY: all test quick verify clean wdbc original
all: wdbc original verify          ## full reproduction (~6 min on one CPU core)
wdbc:
	$(PY) run_all.py --dataset wdbc --stage all
original:
	$(PY) run_all.py --dataset original --stage all
quick:                             ## 1-repeat smoke test, written to results_quick/
	$(PY) run_all.py --dataset wdbc --stage all --quick --out results_quick
	$(PY) run_all.py --dataset original --stage all --quick --out results_quick
test:
	$(PY) -m unittest discover -s tests -v
verify:
	$(PY) verify.py results
clean:
	rm -rf results results_quick
