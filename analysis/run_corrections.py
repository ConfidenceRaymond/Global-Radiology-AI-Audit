"""Run the four corrections on the combined 1,261-submission cohort."""
from pathlib import Path
import argparse
import pandas as pd

from src.corrected_models import MULTISITE, PCCP, GET_BANDS, TRAINING, correct_model
from src.reviewed_input import add_reviewed_variables, load_reviewed


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workbook", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a fresh output directory.")
    frame = add_reviewed_variables(*load_reviewed(args.workbook))[0]
    tabs = []
    for name in (TRAINING, MULTISITE, PCCP, GET_BANDS):
        result = correct_model(frame, frame, name, args.output)
        tabs.append(result.assign(cohort="combined_1265"))
        print(result[["model", "term", "n", "odds_ratio", "ci_low", "ci_high", "p"]].to_string(index=False), flush=True)
    pd.concat(tabs, ignore_index=True).to_csv(args.output / "combined_1265_models.csv", index=False)



if __name__ == "__main__":
    main()
