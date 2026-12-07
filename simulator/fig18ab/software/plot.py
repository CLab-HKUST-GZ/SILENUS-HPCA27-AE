"""Render simulator CSV data into the paper's own vector figure layouts."""
import csv
import math
from pathlib import Path

from raster import png
ROOT = Path(__file__).resolve().parent
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, FloatObject, NameObject

def put(ops, i, argument, value, operator):
    if ops[i][1] != operator:
        raise ValueError(f"Template instruction {i} is {ops[i][1]}, expected {operator}")
    ops[i][0][argument] = FloatObject(value)


def draw(fig, values, out):
    used = set()

    def datum(group, series):
        key = group, series
        value = values[key]
        if key in used or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid datum {key}: {value}")
        used.add(key)
        return value

    writer = PdfWriter(clone_from=ROOT / f"{fig}.pdf")
    resources = writer.pages[0]["/Resources"]["/XObject"]
    form = resources["/Plot"]
    stream = ContentStream(form, writer)
    ops = stream.operations
    if fig == "fig18ab":
        for i, method in enumerate(("Naive Padding", "ZCC", "SPSA", "SILENUS Block", "MInference Padding", "SILENUS V/S")):
            for j, model in enumerate(("Llama", "GLM")):
                index = 177 + 26 * i + 13 * j if i < 4 else 517 + 26 * (i - 4) + 13 * j
                height = datum(model, method) * (137.76 if i < 4 else 51.66)
                put(ops, index, 3, height, b"re")
                if height > 206.64:
                    put(ops, index - 8, 3, height + 0.6, b"re")
    else:
        raise ValueError(fig)
    if used != values.keys():
        raise ValueError(f"Unexpected figure data: {values.keys() - used}")

    replacement = DecodedStreamObject()
    replacement.set_data(stream.get_data())
    for key, value in form.items():
        if key not in ("/Length", "/Filter", "/DecodeParms"):
            replacement[key] = value
    resources[NameObject("/Plot")] = writer._add_object(replacement)
    pdf = out / (fig + ".pdf")
    writer.write(pdf)
    png(pdf, out / (fig + ".png"))


def save_plot(fig, rows, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{fig}_plot_data.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=("group", "series", "value"))
        table.writeheader()
        table.writerows(dict(group=group, series=series, value=value) for (group, series), value in rows.items())
    draw(fig, rows, out)

