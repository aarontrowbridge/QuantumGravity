PYTHON ?= python3
PDFLATEX ?= pdflatex
LAKE ?= lake
PAPER_DIR := paper
PAPER_TEX := closures_gravity.tex
PAPER_JOB := closures_gravity

.PHONY: help lean figures paper throat verify clean

help:
	@echo "Available targets:"
	@echo "  make lean     - Build the Lean library and list the axioms used"
	@echo "  make figures  - Regenerate all figures into paper/figures/"
	@echo "  make paper    - Compile the short paper"
	@echo "  make throat   - Compile the paper on black hole throats"
	@echo "  make verify   - Run path check, Python syntax check, figure smoke tests and the Lean build"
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

throat:
	cd throat && for i in 1 2 3; do $(PDFLATEX) -interaction=nonstopmode -halt-on-error throat_memory.tex > /dev/null || exit 1; done
	rm -f throat/throat_memory.aux throat/throat_memory.log throat/throat_memory.out throat/throat_memory.toc

verify:
	@echo "==> Checking for hardcoded machine paths..."
	@! grep -rn --exclude-dir=.lake --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=preview "[/]home/" .
	@echo "==> Checking Python syntax across numerics/ and throat/..."
	$(PYTHON) -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for d in ('numerics', 'throat') for p in sorted(pathlib.Path(d).rglob('*.py'))]; print('All Python scripts compiled cleanly.')"
	@echo "==> Running figure smoke tests (main01-04 + fig01, fig19, fig20, fig21, fig22)..."
	$(PYTHON) numerics/run_all_figures.py --main --only 1 19 20 21 22
	@if [ -d lean ]; then \
		echo "==> Building the Lean library..."; \
		cd lean && $(LAKE) build && $(LAKE) env lean -DwarningAsError=true Audit.lean; \
	fi

clean:
	rm -f $(PAPER_DIR)/*.aux $(PAPER_DIR)/*.log $(PAPER_DIR)/*.out $(PAPER_DIR)/*.toc $(PAPER_DIR)/*.fls $(PAPER_DIR)/*.fdb_latexmk $(PAPER_DIR)/*.synctex.gz
	rm -f throat/*.aux throat/*.log throat/*.toc throat/*.fls throat/*.fdb_latexmk
	rm -rf throat/__pycache__ throat/checks/__pycache__ throat/simulation/__pycache__ numerics/preview numerics/__pycache__ numerics/tracks/__pycache__ numerics/figures/__pycache__
