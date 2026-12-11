import argparse
import os
from pathlib import Path
from shutil import copyfile

import great_expectations as gx
import pandas as pd
import yaml
from great_expectations import expectations as expect

RAW = Path("data/raw/ai4i2020.csv")
VALIDATED = Path("data/validated/ai4i2020.csv")
CONTRACT = Path("data_contract.yaml")
GX_TYPES = {
    "integer": ["int64"],
    "number": ["int64", "float64"],
    "string": ["str"],
}


def column_expectations(column, rules):
    if not rules["nullable"]:
        yield expect.ExpectColumnValuesToNotBeNull(column=column)
    yield expect.ExpectColumnValuesToBeInTypeList(
        column=column, type_list=GX_TYPES[rules["type"]]
    )
    if "values" in rules:
        yield expect.ExpectColumnValuesToBeInSet(column=column, value_set=rules["values"])
    if "min" in rules:
        yield expect.ExpectColumnValuesToBeBetween(
            column=column, min_value=rules["min"], max_value=rules["max"]
        )
    if "pattern" in rules:
        yield expect.ExpectColumnValuesToMatchRegex(column=column, regex=rules["pattern"])
    if rules.get("unique"):
        yield expect.ExpectColumnValuesToBeUnique(column=column)


def main(raw, write_validated):
    os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")
    columns = yaml.safe_load(CONTRACT.read_text())["columns"]
    frame = pd.read_csv(raw)
    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = {"globally": False}
    asset = context.data_sources.add_pandas(name="ai4i").add_dataframe_asset(name="csv")
    definition = asset.add_batch_definition_whole_dataframe("all_rows")
    suite = context.suites.add(gx.ExpectationSuite(name="ai4i_contract"))
    suite.add_expectation(expect.ExpectTableColumnsToMatchOrderedList(column_list=list(columns)))
    suite.add_expectation(expect.ExpectTableRowCountToBeBetween(min_value=1))
    if list(frame.columns) == list(columns):
        for column, rules in columns.items():
            for expectation in column_expectations(column, rules):
                suite.add_expectation(expectation)

    validation = context.validation_definitions.add(
        gx.ValidationDefinition(name="validate_ai4i", data=definition, suite=suite)
    )
    result = validation.run(
        batch_parameters={"dataframe": frame}, result_format={"result_format": "BASIC"}
    )
    stats = result.statistics
    print(f"Input: {raw} ({len(frame):,} rows)")
    print(f"Great Expectations: {stats['successful_expectations']}/"
          f"{stats['evaluated_expectations']} passed")
    for check in result.results:
        if check.success:
            continue
        config = check.expectation_config
        column = config.kwargs.get("column", "table")
        count = check.result.get("unexpected_count")
        detail = f" ({count} unexpected rows)" if count is not None else ""
        print(f"FAIL {column} | {config.type}{detail}")
    if not result.success:
        print("Validation FAILED. No validated dataset written.")
        return 1

    if not write_validated:
        print("Validation PASSED.")
        return 0

    VALIDATED.parent.mkdir(parents=True, exist_ok=True)
    tmp = VALIDATED.with_suffix(".tmp")
    copyfile(RAW, tmp)
    tmp.replace(VALIDATED)
    print("Validation PASSED. Validated dataset written.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate AI4I data against the contract.")
    parser.add_argument("csv", type=Path, nargs="?",
                        help="Check an alternate CSV without creating a pipeline output.")
    args = parser.parse_args()
    raise SystemExit(main(args.csv or RAW, write_validated=args.csv is None))
