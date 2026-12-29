.PHONY: reset
reset:
	rm -r ./.venv || true
	rm uv.lock || true

.PHONY: install
install:
	uv sync --refresh --reinstall
	uv run maturin develop --release

.PHONY: dev-install
dev-install:
	uv sync --refresh --reinstall --group dev
	uv run maturin develop --release

.PHONY: lint
lint:
	cargo clippy
	uv run ruff check --output-format=full
	uv run ruff format --diff

.PHONY: test
test:
	cargo llvm-cov nextest

DOCS_RUN ?= uv run --group docs --group test
DOCS_HTML := docs/build/html

.PHONY: document
document:
	RUSTDOCFLAGS="$(RUSTDOCFLAGS) -D warnings" cargo doc --workspace --no-deps --target-dir docs/build/cargo
	mkdir -p $(DOCS_HTML)/rust
	cp -R docs/build/cargo/doc/. $(DOCS_HTML)/rust/
	$(DOCS_RUN) sphinx-build -E -W --keep-going -b html -d docs/build/doctrees docs/source $(DOCS_HTML)
	$(DOCS_RUN) python -m pytest -q docs/tests

.PHONY: benchmark
benchmark:
	mkdir -p ./tests/outputs/benchmark
	uv run pytest -v -m benchmark \
		--benchmark-min-rounds=3 \
		--benchmark-save-data \
		--benchmark-time-unit=ms \
		--benchmark-json=./tests/outputs/benchmark/latest.json \
		--benchmark-storage=./tests/outputs/benchmark \
		--benchmark-autosave

