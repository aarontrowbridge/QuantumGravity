PYTHON ?= python3
PDFLATEX ?= pdflatex
LAKE ?= lake
PAPER_DIR := paper
PAPER_TEX := qg_spectral_closures.tex
PAPER_JOB := qg_spectral_closures_v35

.PHONY: help lean figures paper verify clean

help:
	@echo "Available targets:"
	@echo "  make lean     - Build and verify all 132 Lean 4 proofs (0 sorry)"
	@echo "  make figures  - Regenerate all 26 publication vector PDFs (4 main + 22 appendix) into paper/figures/"
	@echo "  make paper    - Compile paper/qg_spectral_closures_v35.pdf (3 pdflatex passes)"
	@echo "  make verify   - Run path hygiene, Python syntax checks, figure smoke tests, and Lean verification"
	@echo "  make clean    - Remove LaTeX auxiliary files, Python caches, and preview PNGs"

lean:
	@if [ ! -d lean ]; then \
		echo "Error: lean/ directory not found."; exit 1; \
	fi
	cd lean && $(LAKE) build && $(LAKE) env lean -DwarningAsError=true Audit.lean

figures:
	$(PYTHON) numerics/run_all_figures.py

paper:
	cd $(PAPER_DIR) && \
		$(PDFLATEX) -interaction=nonstopmode -jobname=$(PAPER_JOB) $(PAPER_TEX) > /dev/null && \
		$(PDFLATEX) -interaction=nonstopmode -jobname=$(PAPER_JOB) $(PAPER_TEX) > /dev/null && \
		$(PDFLATEX) -interaction=nonstopmode -jobname=$(PAPER_JOB) $(PAPER_TEX)
	rm -f $(PAPER_DIR)/$(PAPER_JOB).aux $(PAPER_DIR)/$(PAPER_JOB).log $(PAPER_DIR)/$(PAPER_JOB).out $(PAPER_DIR)/$(PAPER_JOB).toc

verify:
	@echo "==> Checking for hardcoded machine paths..."
	@! grep -rn --exclude-dir=.lake --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=preview "[/]home/" .
	@echo "==> Checking Python syntax across numerics/..."
	$(PYTHON) -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for p in sorted(pathlib.Path('numerics').rglob('*.py'))]; print('All Python scripts compiled cleanly.')"
	@echo "==> Running figure smoke tests (main01-04 + fig01, fig19, fig20, fig21, fig22)..."
	$(PYTHON) numerics/run_all_figures.py --main --only 1 19 20 21 22
	@if [ -d lean ]; then \
		echo "==> Verifying Lean 4 proofs (132/132)..."; \
		cd lean && $(LAKE) build && $(LAKE) env lean -DwarningAsError=true Audit.lean; \
	fi

clean:
	rm -f $(PAPER_DIR)/*.aux $(PAPER_DIR)/*.log $(PAPER_DIR)/*.out $(PAPER_DIR)/*.toc $(PAPER_DIR)/*.fls $(PAPER_DIR)/*.fdb_latexmk $(PAPER_DIR)/*.synctex.gz
	rm -rf numerics/preview numerics/__pycache__ numerics/tracks/__pycache__ numerics/figures/__pycache__
