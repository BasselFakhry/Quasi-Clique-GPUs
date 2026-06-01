import argparse
import csv
from pathlib import Path


def sum_second_row(csv_path: Path) -> int:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"{csv_path.name} does not contain a second row.")

    second_row = [value.strip() for value in rows[1] if value.strip()]

    try:
        return sum(int(value) for value in second_row)
    except ValueError as exc:
        raise ValueError(
            f"{csv_path.name} contains a non-integer value in the second row."
        ) from exc


def build_output_path(input_dir: Path, output_name: str | None) -> Path:
    script_dir = Path(__file__).resolve().parent
    if output_name:
        return script_dir / output_name
    return script_dir / f"{input_dir.name}.csv"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sum the numbers in the second row of every CSV file in a folder "
            "and write a summary CSV in the main directory."
        )
    )
    parser.add_argument(
        "folder_path",
        help="Path to the folder that contains the CSV files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional output CSV file name. Default: <folder_name>_summary.csv",
    )
    args = parser.parse_args()

    input_dir = Path(args.folder_path).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"{input_dir} is not a valid directory.")

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files were found in {input_dir}.")

    output_path = build_output_path(input_dir, args.output)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "sum"])

        for csv_file in csv_files:
            writer.writerow([csv_file.name[:-4], sum_second_row(csv_file)])

    print(f"Summary written to: {output_path}")


if __name__ == "__main__":
    main()