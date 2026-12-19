PYTHON ?= python
WORKERS ?= 4
export PYTHONPATH := src
export PYTHONDONTWRITEBYTECODE := 1
export MPLBACKEND := Agg

.PHONY: check reproduce
check:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) scripts/rebuild.py

reproduce: check
	$(PYTHON) scripts/replay_seeds.py --workers $(WORKERS)
	$(PYTHON) scripts/run_camera_ready_sensitivity.py --workers $(WORKERS) --output reproduced/sensitivity
	$(PYTHON) scripts/run_robot_pilot_v1.py --output reproduced/robot
	$(PYTHON) scripts/compare_reruns.py
