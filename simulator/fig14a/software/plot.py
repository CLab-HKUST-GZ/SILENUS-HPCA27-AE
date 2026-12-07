"""Render simulator CSV data into the paper's own vector figure layouts."""
import csv
import math
from pathlib import Path

from raster import png
ROOT = Path(__file__).resolve().parent
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, FloatObject, NameObject, ByteStringObject

FIG14_METHODS = ("SALO2-Static", "SALO2-Dynamic", "XAttention", "MInference", "PRISM", "SOFA",
                 "SILENUS", "PADE-INT8", "SILENUS-INT8")
FIG14_GROUPS = ("Llama 4K", "Llama 128K", "GLM 4K", "GLM 128K", "Qwen3-VL short", "Qwen3-VL long")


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
    if fig == "fig14a":
        # Keep the published panel geometry and extend the shared vertical
        # scale when a measured result would otherwise be clipped.
        tick_tenths = max(5, math.ceil(max(values.values()) * 10 / 3 - 1e-12))
        scale = 84.672 / (3 * tick_tenths / 10)
        if tick_tenths != 5:
            for j, index in enumerate((162, 188, 214), start=1):
                original, operator = ops[index]
                if operator != b"Tj" or str(original[0]) != f"{j * 0.5:.1f}":
                    raise ValueError("Unexpected Fig. 14(a) tick label")
                encoding = "utf-16be" if b"\x00" in original[0].original_bytes else "ascii"
                original[0] = ByteStringObject(f"{j * tick_tenths / 10:.1f}".encode(encoding))
            for index in (248, 1244, 2128):
                put(ops, index, 5, 51.048 + scale, b"cm")
        for n, method in enumerate(FIG14_METHODS):
            for i, group in enumerate(FIG14_GROUPS):
                h = datum(group, method + "/compute")
                m = datum(group, method + "/traffic")
                rect = 279 + 78 * n + 13 * i if n < 7 else 1275 + 78 * (n - 7) + 13 * i
                marker_start = 827 + 34 * n if n < 7 else 1449 + 34 * (n - 7)
                put(ops, rect, 3, scale * h, b"re")
                put(ops, marker_start + 4 * i - 1, 5, 51.048 + scale * m, b"cm")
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

