PYTHON ?= .venv/bin/python

.PHONY: all

all:
	"$(PYTHON)" -m expectimax_backend.build
