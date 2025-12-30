# Edge AI Commons Makefile
#
# Common commands for development and deployment

.PHONY: help install dev test lint format clean docker-build docker-up docker-down

# Default target
help:
	@echo "Edge AI Commons - Available commands:"
	@echo ""
	@echo "Development:"
	@echo "  make install      Install package in development mode"
	@echo "  make dev          Install with all dev dependencies"
	@echo "  make test         Run tests"
	@echo "  make lint         Run linters"
	@echo "  make format       Format code"
	@echo "  make clean        Clean build artifacts"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build Build Docker images"
	@echo "  make docker-up    Start development containers"
	@echo "  make docker-down  Stop development containers"
	@echo "  make docker-logs  View container logs"
	@echo ""
	@echo "Jetson:"
	@echo "  make jetson-build Build Jetson inference image"
	@echo ""

# ============================================
# Development
# ============================================

install:
	pip install -e .

dev:
	pip install -e ".[dev,inference,api,database,metrics]"

test:
	pytest tests/ -v --cov=edge_ai_commons --cov-report=html

test-fast:
	pytest tests/ -v -x --tb=short

lint:
	ruff check src/ tests/
	mypy src/

format:
	black src/ tests/
	ruff check --fix src/ tests/

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# ============================================
# Docker - Training Server
# ============================================

docker-build:
	docker build -f docker/base-training.Dockerfile -t edge-ai-commons:training .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

docker-shell:
	docker-compose -f docker/docker-compose.yml exec training /bin/bash

docker-clean:
	docker-compose -f docker/docker-compose.yml down -v --rmi local

# ============================================
# Docker - Jetson Nano
# ============================================

jetson-build:
	docker build -f docker/base-inference.Dockerfile -t edge-ai-commons:jetson .

jetson-run:
	docker run --runtime nvidia \
		--device /dev/video0 \
		-p 8000:8000 \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/logs:/app/logs \
		-it edge-ai-commons:jetson

# ============================================
# Database
# ============================================

db-migrate:
	alembic upgrade head

db-rollback:
	alembic downgrade -1

db-reset:
	docker-compose -f docker/docker-compose.yml down postgres
	docker volume rm edge-ai-commons_postgres_data || true
	docker-compose -f docker/docker-compose.yml up -d postgres

# ============================================
# Model Conversion
# ============================================

# Convert ONNX to TensorRT on Jetson
# Usage: make trt-convert ONNX=model.onnx OUTPUT=model.engine
trt-convert:
	@if [ -z "$(ONNX)" ]; then echo "Usage: make trt-convert ONNX=model.onnx OUTPUT=model.engine"; exit 1; fi
	trtexec --onnx=$(ONNX) --saveEngine=$(OUTPUT) --fp16 --workspace=2048

# Validate ONNX model
onnx-check:
	@if [ -z "$(ONNX)" ]; then echo "Usage: make onnx-check ONNX=model.onnx"; exit 1; fi
	python -c "import onnx; model = onnx.load('$(ONNX)'); onnx.checker.check_model(model); print('Model is valid')"

# ============================================
# Frontend
# ============================================

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

# ============================================
# Release
# ============================================

build:
	python -m build

publish-test:
	python -m twine upload --repository testpypi dist/*

publish:
	python -m twine upload dist/*
