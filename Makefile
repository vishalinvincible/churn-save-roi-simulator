.PHONY: setup data train test web web-build

export PATH := $(HOME)/.local/bin:$(PATH)

setup:
	uv sync

data:
	uv run churn-save download

train:
	uv run churn-save train

test:
	uv run pytest

web:
	cd web && npm install && npm run dev

web-build:
	cd web && npm install && npm run build
