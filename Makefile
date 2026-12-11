.PHONY: install install-core lint typecheck test data splits smoke-train train domain-eval general-eval forgetting cost api docker-build up clean

install:
	pip install -e ".[train,rag,eval,dev]"

install-core:  # CI/lightweight: no torch
	pip install -e ".[dev]"

lint:
	ruff check src tests

typecheck:
	mypy src

test:
	pytest

data:
	python -m legal_qlora.data.load --out-dir data/cuad

splits:
	python -m legal_qlora.data.prep --cuad-dir data/cuad --out-dir data/processed

smoke-train:  # run inside Colab T4; ~30 min, verifies no OOM at seq 4096
	python -m legal_qlora.finetune.qlora_train --max-steps 20 --smoke

train:  # run inside Kaggle GPU T4 x2 notebook (see notebooks/)
	python -m legal_qlora.finetune.qlora_train --push-adapter "$(ADAPTER_REPO_ID)"

domain-eval:
	python -m legal_qlora.eval_domain.run_domain_eval --split test --arm ft --out results/domain_ft.json

general-eval:
	python -m legal_qlora.eval_general.run_general_eval --stage post --out results/general_post.json

forgetting:
	python -m legal_qlora.forgetting.report --pre results/general_pre.json --post results/general_post.json --out results/forgetting.json

cost:
	python -m legal_qlora.eval_domain.run_domain_eval --split test --arm ft --measure-cost --out results/domain_ft_cost.json

api:
	uvicorn legal_qlora.api.main:app --reload --port 8000

docker-build:
	docker build -t legal-qlora-api .

up:
	docker compose --profile app up --build

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__
