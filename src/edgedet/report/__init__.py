"""Tables and figures of the paper, built from the result files.

Nothing is measured here. Every number is read from a JSON file under
results/, as the runs of notebooks 01 to 07 wrote it.

results.py  reads the result files into one object.
tables.py   the tables, as Markdown, LaTeX and CSV.
figures.py  the figures, as PNG and PDF.
build.py    writes all of them into a folder, for notebook 08.
"""
