"""Write every table and figure into a folder. Notebook 08 calls this.

    <target>/tables/<name>.tex   one LaTeX float for each table
    <target>/tables/<name>.csv   the same table as data
    <target>/tables/tables.md    all tables in one Markdown file
    <target>/figures/<name>.png  each figure for the screen
    <target>/figures/<name>.pdf  and for the paper
"""

from __future__ import annotations

from pathlib import Path

from edgedet.report import figures, results, tables


def build(source: Path, target: Path, config: dict) -> tuple[results.Results, list[tables.Table], list[Path]]:
    """Read the result files below `source` and write the tables and figures below `target`.

    Returns what was read, the tables and the PNG files of the figures.
    """
    read = results.load(source, config["bench_platforms"])
    made = tables.all_tables(read, config)
    folder = target / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for table in made:
        (folder / f"{table.name}.tex").write_text(table.latex(), encoding="utf-8", newline="\n")
        (folder / f"{table.name}.csv").write_text(table.csv(), encoding="utf-8", newline="\n")
    text = "# Tables\n\nWritten by notebook 08 from the files under `results/`. Do not edit by hand.\n"
    text += "".join(f"\n## {table.name}\n\n{table.caption}\n\n{table.markdown()}\n" for table in made)
    (folder / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    return read, made, figures.all_figures(read, config, target / "figures")
