PYTHON ?= python

.PHONY: run test
run:
	docker compose up -d --wait
	$(PYTHON) -m ragdemo.run

test:
	$(PYTHON) -m pytest
