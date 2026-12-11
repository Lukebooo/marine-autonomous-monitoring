"""Top-level runnable entrypoint for the Sustainable Marine Autonomous Monitoring project."""

import os
from main import run_full_pipeline


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    run_full_pipeline(n_scenarios=50, output_dir=os.path.join(base_dir, "outputs"))
