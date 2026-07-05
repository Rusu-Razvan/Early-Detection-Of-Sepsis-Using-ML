from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT.parent / f"{PROJECT_ROOT.name}_small.zip"

EXCLUDED_DIRS = {".venv", ".agents", "__pycache__", ".git"}
EXCLUDED_NAMES = {".gitignore"}
EXCLUDED_FILES = {Path("Data/Dataset.csv")}
EXCLUDED_SUFFIXES = {".zip"}
EXCLUDED_PATH_ROOTS = {
    Path("Results"),
}


def should_exclude(file_path: Path, output_path: Path) -> bool:
    if file_path.resolve() == output_path.resolve():
        return True

    relative_path = file_path.relative_to(PROJECT_ROOT)

    if relative_path in EXCLUDED_FILES:
        return True

    if relative_path.name in EXCLUDED_NAMES:
        return True

    if relative_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True

    if any(part in EXCLUDED_DIRS for part in relative_path.parts):
        return True

    for excluded_root in EXCLUDED_PATH_ROOTS:
        if relative_path == excluded_root or excluded_root in relative_path.parents:
            return True

    return False


def collect_files(output_path: Path) -> list[Path]:
    print(f"[1/4] Scanning project tree: {PROJECT_ROOT}")
    files: list[Path] = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if should_exclude(path, output_path):
            continue
        files.append(path)
    print(f"[2/4] Selected {len(files)} files for the archive")
    return files


def create_archive(output_path: Path) -> None:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"[2/4] Removing existing archive: {output_path}")
        output_path.unlink()

    files = collect_files(output_path)

    print(f"[3/4] Creating archive: {output_path}")
    with zipfile.ZipFile(output_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        total = len(files)
        for index, file_path in enumerate(files, start=1):
            relative_path = file_path.relative_to(PROJECT_ROOT)
            print(f"    adding {index}/{total}: {relative_path}")
            archive.write(file_path, arcname=relative_path.as_posix())

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[4/4] Done: {output_path}")
    print(f"Archive size: {size_mb:.2f} MB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a clean ZIP archive of the project while skipping generated files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output ZIP path (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_archive(args.output)


if __name__ == "__main__":
    main()