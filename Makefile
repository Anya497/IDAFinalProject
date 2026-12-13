PYTHON := .venv/bin/python
RESULTS ?= $(HOME)/Desktop/IDA_results
NOTEBOOK_DIR := ../IDA_walkthrough

.PHONY: all run notebook

all: run

.venv/bin/python:
	uv venv --python 3.12 .venv

.venv/.ida-ready: pyproject.toml | .venv/bin/python
	uv pip install --python $(PYTHON) -e . ipykernel jupyterlab
	touch $@

.venv/.ida-kernel: .venv/.ida-ready
	$(PYTHON) -m ipykernel install --user --name ida-final --display-name "IDA Final Project"
	touch $@

run: .venv/.ida-kernel
	PYTHONPATH=src $(PYTHON) scripts/run_final_study.py --mode all --output-dir "$(RESULTS)"
	@open "$(RESULTS)/overview.png" || true
	@open "$(RESULTS)/summary.txt" || true

notebook: .venv/.ida-kernel
	cd "$(NOTEBOOK_DIR)" && ../IDAFinalProject/$(PYTHON) -m jupyter lab IDA_study_walkthrough.ipynb
