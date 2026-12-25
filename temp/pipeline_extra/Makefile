VENV := ../../.venv

.PHONY: all verbatim loss-mia
.SILENT: all verbatim loss-mia

all:
	echo "===========================| No target selected. Abort."

verbatim:
	echo "===========================| Verbatim Record Autocompletion test started..."
	$(VENV)/bin/python verbatim/verbatim.py $(config)
	echo "===========================| Verbatim Record Autocompletion test completed."

loss-mia:
	echo "===========================| LOSS-MIA evaluation started..."
	$(VENV)/bin/python loss-mia/lossmia.py $(config)
	echo "===========================| LOSS-MIA evaluation completed."
