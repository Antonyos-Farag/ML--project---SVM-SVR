.PHONY: help install train train-fast tune predict test app clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	pip install -r requirements.txt

train: ## Train the full SVR model
	python scripts/train.py

train-fast: ## Train on the 8,000-row subsample
	python scripts/train.py --fast

tune: ## Run the C x epsilon hyperparameter sweep
	python scripts/tune.py

predict: ## Single prediction (override variables: make predict DEMAND=40 SUPPLY=10 TEMP_C=5 RAIN=1 WEEKEND=1)
	python scripts/predict.py --demand $(DEMAND) --supply $(SUPPLY) --temp-c $(TEMP_C) --rain $(RAIN) --weekend $(WEEKEND)

test: ## Run the test suite
	pytest

app: ## Launch the Streamlit demo
	streamlit run app/streamlit_app.py

clean: ## Remove caches and generated artifacts
	rm -rf __pycache__ .pytest_cache .ruff_cache **/__pycache__ **/*.pyc