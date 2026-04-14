from pathlib import Path
import shutil

import kagglehub
import pandas as pd


DATASET_HANDLE = "uciml/internet-advertisements-data-set"
RAW_FILENAME = "add.csv"


def download_raw_dataset(raw_output_path: Path) -> None:
    """
    Download the dataset with kagglehub and copy the CSV into data/raw/add.csv.
    """
    dataset_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    source_csv_path = dataset_dir / RAW_FILENAME

    if not source_csv_path.exists():
        csv_files = sorted(dataset_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file was found in the downloaded dataset directory: {dataset_dir}"
            )
        source_csv_path = csv_files[0]

    shutil.copy2(source_csv_path, raw_output_path)


def load_and_clean_dataset(raw_input_path: Path) -> tuple[pd.DataFrame, int, int, int]:
    """
    Load the raw CSV, treat nulls and '?' as missing, and remove incomplete rows.
    """
    dataframe = pd.read_csv(raw_input_path, dtype=str)

    index_columns = [
        column_name for column_name in dataframe.columns if str(column_name).startswith("Unnamed:")
    ]
    if index_columns:
        dataframe = dataframe.drop(columns=index_columns)

    dataframe = dataframe.apply(
        lambda column: column.str.strip() if column.dtype == "object" else column
    )
    dataframe = dataframe.replace({"": pd.NA, "?": pd.NA})

    rows_before = len(dataframe)
    cleaned_dataframe = dataframe.dropna(axis=0, how="any").copy()
    rows_after = len(cleaned_dataframe)
    rows_removed = rows_before - rows_after

    return cleaned_dataframe, rows_before, rows_removed, rows_after


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    raw_csv_path = raw_dir / RAW_FILENAME
    cleaned_csv_path = processed_dir / "clean_data.csv"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    download_raw_dataset(raw_csv_path)
    cleaned_dataframe, rows_before, rows_removed, rows_after = load_and_clean_dataset(
        raw_csv_path
    )
    cleaned_dataframe.to_csv(cleaned_csv_path, index=False)

    print(f"Number of rows before preprocessing: {rows_before}")
    print(f"Number of rows removed: {rows_removed}")
    print(f"Number of rows remaining after preprocessing: {rows_after}")
    print("Reason for removal: rows containing null, missing, or '?' values")


if __name__ == "__main__":
    main()
