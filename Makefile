# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

VENV := .venv
PYTHON_VERSION := 3.13.15
PY_DIRS := generation validation results gui demo generation.py validation.py results.py gui.py
JSON_DIR := configs

.PHONY: all setup reset_venv lock reset_data zip_data check format
.SILENT: all setup reset_venv lock reset_data zip_data check format

all:
	echo "===========================| No target selected. Abort."

reset_venv:
	echo "===========================| ResetVenv started..."
	echo "  cleaning old virtual environment..."
	rm -rf $(VENV)
	echo "===========================| ResetVenv completed."

setup:
	echo "===========================| Setup started..."
	$(MAKE) --no-print-directory reset_venv
	echo "  installing Python $(PYTHON_VERSION)..."
	uv python install $(PYTHON_VERSION)
	echo "  creating virtual environment with Python $(PYTHON_VERSION)..."
	uv venv $(VENV) --python $(PYTHON_VERSION)
	echo "  installing requirements..."
	uv pip install -r requirements.txt --python $(VENV)
	echo "===========================| Setup completed."

lock:
	echo "===========================| Lock started..."
	echo "  compiling requirements.in into requirements.txt..."
	uv pip compile requirements.in -o requirements.txt
	echo "===========================| Lock completed."

reset_data:
	echo "===========================| ResetData started..."
	read -p "  Are you sure you want to delete adapters, synthetics and results? [y/N] " ans; \
	if [ "$$ans" = "y" ] || [ "$$ans" = "Y" ]; then \
		echo "  cleaning up data/adapters..."; \
		rm -rf data/adapters/; \
		echo "  cleaning up data/synthetics..."; \
		rm -rf data/synthetics/; \
		echo "  cleaning up data/results..."; \
		rm -rf data/results/; \
		echo "  done."; \
	else \
		echo "  operation aborted."; \
	fi
	echo "===========================| ResetData completed."

zip_data:
	echo "===========================| ZipData started..."
	if [ -d "data" ]; then \
		echo "  creating data.tar.gz..."; \
		tar -czf data.tar.gz data/; \
		echo "  done. Archive created as data.tar.gz"; \
	else \
		echo "  error                 : 'data/' directory not found. Abort."; \
	fi
	echo "===========================| ZipData completed."

check:
	echo "===========================| Check started..."
	echo "  configs               : $$(find configs -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')"
	echo "  adapters              : $$(if [ -d data/adapters ]; then find data/adapters -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' '; else echo 0; fi)"
	echo "  synthetics            : $$(if [ -d data/synthetics ]; then find data/synthetics -maxdepth 1 -name '*.json' | wc -l | tr -d ' '; else echo 0; fi)"
	echo "  results               : $$(if [ -d data/results ]; then find data/results -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' '; else echo 0; fi)"
	echo "===========================| Check completed."

format:
	echo "===========================| Format started..."
	echo "  sorting python imports..."
	$(VENV)/bin/ruff check --select I --fix $(PY_DIRS)
	echo "  formatting python code..."
	$(VENV)/bin/ruff format $(PY_DIRS)
	echo "  formatting json files in $(JSON_DIR)/..."
	find $(JSON_DIR) -name "*.json" \
		-exec sh -c '$(VENV)/bin/python -m json.tool --indent 2 --no-ensure-ascii "$$1" > "$$1.tmp" && mv "$$1.tmp" "$$1" || rm -f "$$1.tmp"' _ {} \;
	echo "===========================| Format completed."
