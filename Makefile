PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTEST := $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)
PIP := $(if $(wildcard .venv/bin/pip),.venv/bin/pip,pip)

.PHONY: setup data features labels models ensemble conformal online backtest report test status all submission clean

setup:
	@if [ ! -d .venv ]; then python3 -m venv .venv; fi
	$(PIP) install --upgrade pip
	@if [ -f requirements.lock.txt ]; then $(PIP) install -r requirements.lock.txt; fi
	$(PIP) install -e . --no-deps
	@mkdir -p data/raw data/interim data/processed data/snapshots models/artifacts registry reports/figures reports/tables reports/main_report reports/model_card reports/validation_pack reports/case_studies slides scripts notebooks r

data:
	$(PYTHON) -m regime.data.pipeline

features:
	$(PYTHON) -m regime.features.build

labels:
	$(PYTHON) -m regime.labels.hmm_labels

models:
	$(PYTHON) -m regime.models.run_all

ensemble:
	$(PYTHON) -m regime.ensemble.run_all

conformal:
	$(PYTHON) -m regime.conformal.run_all

online:
	$(PYTHON) scripts/online_loop.py

backtest:
	$(PYTHON) -m regime.backtest.run_all

report:
	$(PYTHON) scripts/build_report.py

test:
	$(PYTEST) -m "unit"

status:
	$(PYTHON) scripts/status.py

all: data features labels models ensemble conformal online backtest report

submission:
	$(PYTHON) scripts/build_submission.py
