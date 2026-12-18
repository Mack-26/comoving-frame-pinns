# Reproduce every number, table and figure in the paper.
#   make env        create the virtualenv with pinned versions
#   make data       download the real wind record used in the 2D experiments (Open-Meteo ERA5-based archive)
#   make sweep1d    run all 1D experiments (~530 runs; use WORKERS=40 on a many-core machine)
#   make sweep2d    run all 2D experiments (~280 runs)
#   make tables figures   rebuild paper/tab_*.tex and paper/figures/*.pdf from the result JSONs
# Every run is deterministic given its seed (CPU, single thread); result JSONs are checked in under experiments/results*.

PY      ?= .venv/bin/python
WORKERS ?= 8
EXP      = experiments

.PHONY: env data sweep1d sweep2d tables figures all arxiv

env:
	python3.12 -m venv .venv
	.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt

data: $(EXP)/data/delhi_wind_2025-11.json

$(EXP)/data/delhi_wind_2025-11.json:
	mkdir -p $(EXP)/data
	curl -s "https://archive-api.open-meteo.com/v1/archive?latitude=28.61&longitude=77.21&start_date=2025-11-01&end_date=2025-11-30&hourly=wind_speed_10m,wind_direction_10m&wind_speed_unit=ms&timezone=UTC" -o $@

sweep1d:
	cd $(EXP) && OMP_NUM_THREADS=1 ../$(PY) sweep.py --exp all --out results --workers $(WORKERS)
	cd $(EXP) && OMP_NUM_THREADS=1 ../$(PY) sweep.py --exp causal --out results --workers $(WORKERS)

sweep2d: data
	cd $(EXP) && cp data/delhi_wind_2025-11.json . && OMP_NUM_THREADS=1 ../$(PY) sweep2d.py --out results2d --workers $(WORKERS)

tables figures:
	cd $(EXP) && ../$(PY) analyze2.py --res results --paper ../paper
	cd $(EXP) && ../$(PY) audit.py
	cd $(EXP) && ../$(PY) etex_analyze.py && ../$(PY) etex_analyze.py --affine 1 --name tab_etex_aff_rows.tex
	cd $(EXP) && ../$(PY) fig1.py --fields figruns --out ../paper/figures/fig1.pdf

all: env data sweep1d sweep2d tables

# arXiv source package for the non-anonymous preprint -> paper/arxiv.tar.gz (bibliography inlined from the .bbl)
arxiv:
	cd paper && python3 make_icml.py && tectonic -X compile --keep-intermediates main_preprint.tex
	mkdir -p paper/arxiv/figures
	cd paper && cp main_preprint.bbl arxiv/main.bbl && cp numbers.tex icml2027.sty icml2027.bst arxiv/ \
	  && cp $$(grep -oE 'tab_[A-Za-z0-9_]+\.tex' main_preprint.tex | sort -u) arxiv/ \
	  && cp $$(grep -oE 'figures/[A-Za-z0-9_]+\.pdf' main_preprint.tex | sort -u) arxiv/figures/ \
	  && sed 's/^\\bibliography{references}/\\input{main.bbl}/' main_preprint.tex > arxiv/main.tex
	cd paper/arxiv && tectonic -X compile main.tex && COPYFILE_DISABLE=1 tar czf ../arxiv.tar.gz main.tex main.bbl numbers.tex icml2027.sty icml2027.bst tab_*.tex figures
	@echo "wrote paper/arxiv.tar.gz (test build: paper/arxiv/main.pdf)"
