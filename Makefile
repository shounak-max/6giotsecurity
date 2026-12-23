.PHONY: tests confirmatory review-experiments review-sweep review-analysis review-figures review-smoke

PYTHON ?= python
REVIEW_SEEDS=3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020

tests:
	$(PYTHON) -m pytest tests -q

confirmatory:
	$(PYTHON) scripts/run_confirmatory_benchmark.py

review-experiments:
	$(PYTHON) scripts/run_review_experiments.py --mode all --seeds $(REVIEW_SEEDS) --output results/review_experiments_all.json

review-sweep:
	$(PYTHON) scripts/run_review_experiments.py --mode sweep --seeds $(REVIEW_SEEDS) --output results/review_experiments_sweep.json

review-analysis:
	$(PYTHON) paper/analysis.py --input results/review_experiments_all.json --output paper/analysis_out_all.json

review-figures:
	$(PYTHON) paper/make_figs.py --input paper/analysis_out_all.json --figdir paper/figs/all

review-smoke:
	$(PYTHON) scripts/run_review_experiments.py --mode sweep --seeds 3001 3002 --samples 2500 --rounds 5 --output results/review_experiment_smoke.json
