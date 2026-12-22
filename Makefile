.PHONY: tests confirmatory review-experiments review-sweep review-analysis review-figures review-smoke

REVIEW_SEEDS=3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015 3016 3017 3018 3019 3020

tests:
	.\\.venv\\Scripts\\python.exe -m pytest tests -q

confirmatory:
	.\\.venv\\Scripts\\python.exe scripts\\run_confirmatory_benchmark.py

review-experiments:
	.\\.venv\\Scripts\\python.exe scripts\\run_review_experiments.py --mode all --seeds $(REVIEW_SEEDS) --output results\\review_experiments_all_20261222.json

review-sweep:
	.\\.venv\\Scripts\\python.exe scripts\\run_review_experiments.py --mode sweep --seeds $(REVIEW_SEEDS) --output results\\review_experiments_sweep_20261222.json

review-analysis:
	.\\.venv\\Scripts\\python.exe paper\\analysis.py --input results\\review_experiments_all_20261222.json --output paper\\analysis_out_all_20261222.json

review-figures:
	.\\.venv\\Scripts\\python.exe paper\\make_figs.py --input paper\\analysis_out_all_20261222.json --figdir paper\\figs\\all_20261222

review-smoke:
	.\\.venv\\Scripts\\python.exe scripts\\run_review_experiments.py --mode sweep --seeds 3001 3002 --samples 2500 --rounds 5 --output results\\review_experiment_smoke_20261222.json
