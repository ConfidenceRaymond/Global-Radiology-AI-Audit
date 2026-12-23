"""Execute the updated notebook for one cohort and export the evaluated notebook."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import traceback

import nbformat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cohort = "combined_1265"
    root = Path(__file__).resolve().parent
    output = (args.output or root / "runs" / cohort).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"A run already exists at {output}. Use a fresh output path.")
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(AUDIT_ROOT=str(root),
                      AUDIT_WORKBOOK=str(args.workbook.resolve()), AUDIT_OUTPUT=str(output))
    source = root / "notebooks" / "fda_analysis.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    log, errors = [], []
    namespace = {"__name__": "__main__"}
    count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        stream = io.StringIO()
        cell.outputs = []
        try:
            with redirect_stdout(stream), redirect_stderr(stream):
                exec(compile(cell.source, f"Notebook cell {index}", "exec"), namespace)
            print(f"{cohort} · cell {index} passed", flush=True)
        except Exception as error:
            details = traceback.format_exc()
            errors.append({"cell": index, "type": type(error).__name__, "message": str(error), "traceback": details})
            cell.outputs.append(nbformat.v4.new_output(
                "error", ename=type(error).__name__, evalue=str(error), traceback=details.splitlines()
            ))
            print(f"{cohort} · cell {index} error: {error}", flush=True)
            if index <= 5:
                break
        finally:
            if "plt" in namespace:
                namespace["plt"].close("all")
        printed = stream.getvalue()
        if printed:
            cell.outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=printed))
            log.append(f"Cell {index}\n{printed}")
        cell.execution_count = count

    (output / "notebook_run.txt").write_text("\n".join(log), encoding="utf-8")
    (output / "run_status.json").write_text(json.dumps(
        {"cohort": cohort, "code_cells_attempted": count, "cell_errors": errors},
        indent=2,
    ) + "\n", encoding="utf-8")
    nbformat.write(notebook, output / f"fda_analysis_{cohort}_executed.ipynb")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
