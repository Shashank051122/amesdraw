PYTHON ?= python3

.PHONY: setup check-ollama data train run test lint

setup:
	$(PYTHON) manage.py setup

check-ollama:
	$(PYTHON) manage.py check-ollama

data:
	$(PYTHON) manage.py data

train:
	$(PYTHON) manage.py train

run:
	$(PYTHON) manage.py run

test:
	$(PYTHON) manage.py test

lint:
	$(PYTHON) manage.py lint
