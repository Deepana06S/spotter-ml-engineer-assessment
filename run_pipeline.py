from __future__ import annotations

import argparse
import subprocess
import sys

from src.evaluate import run_evaluation
from src.predict import generate_all_predictions
from src.train import train_final_model
from src.utils import get_logger, load_config, resolve_path

logger = get_logger("pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Spotter freight rate ML pipeline.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip chronological evaluation suite.")
    parser.add_argument("--run-scorer", action="store_true", help="Run official score.py after predicting.")
    args = parser.parse_args()

    cfg = load_config()
    if not args.skip_eval:
        logger.info("=== STEP 1/3: Running chronological evaluation suite ===")
        run_evaluation(cfg)

    logger.info("=== STEP 2/3: Training final model on full development set ===")
    train_final_model(cfg)

    logger.info("=== STEP 3/3: Generating validation & December predictions ===")
    val_out, dec_out = generate_all_predictions(cfg)

    if args.run_scorer:
        logger.info("=== Running official score.py ===")
        scorer_path = resolve_path("score.py")
        cmd = [
            sys.executable,
            str(scorer_path),
            "--predictions",
            str(val_out),
            "--december-predictions",
            str(dec_out),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
