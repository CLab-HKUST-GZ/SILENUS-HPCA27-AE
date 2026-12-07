"""Render simulator CSV data into the paper's own vector figure layouts."""
import csv
import math
from pathlib import Path

from raster import png
ROOT = Path(__file__).resolve().parent
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, FloatObject, NameObject, ByteStringObject

ACCELERATORS = ("SILENUS", "SALO2(S)", "SALO2(D)", "SOFA", "PADE")
THROUGHPUT = ("SOFA", "SALO2(S)", "SALO2(D)", "SILENUS", "PADE", "SILENUS (INT8)")
EFFICIENCY = ("SALO2(S/D)", "SOFA", "SILENUS", "PADE", "SILENUS (INT8)")
PREDICTION = ("Llama 64K", "Llama 128K", "GLM 128K", "GLM 1M")


def put(ops, i, argument, value, operator):
    if ops[i][1] != operator:
        raise ValueError(f"Template instruction {i} is {ops[i][1]}, expected {operator}")
    ops[i][0][argument] = FloatObject(value)


def path_height(ops, i, height):
    base = float(ops[i][0][1])
    for j in (i + 2, i + 3):
        put(ops, j, 1, base + height, b"l")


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
    if fig == "fig14b":
        for size, line, dot in (("64K", 1846, 1859), ("128K", 1887, 1901)):
            latencies = [datum(size, method) for method in ACCELERATORS]
            start = 51.048 + 70.56 * latencies[0]
            put(ops, line, 5, start, b"cm")
            for i, latency in enumerate(latencies):
                y = 51.048 + 70.56 * latency
                put(ops, dot + 4 * i, 5, y, b"cm")
                if i:
                    put(ops, line + i + 1, 1, y - start, b"l")
    elif fig == "fig15":
        for i, group in enumerate(THROUGHPUT):
            path_height(ops, (207, 222, 237, 252, 455, 470)[i],
                        datum(group, "sparse") * (4.5864 if i < 4 else 7.644))
            path_height(ops, (559, 574, 589, 604, 701, 716)[i], datum(group, "dense") * 38.22)
    elif fig == "fig16":
        for i, group in enumerate(EFFICIENCY):
            path_height(ops, (225, 240, 255, 458, 473)[i],
                        datum(group, "area") * (26.901 if i < 3 else 1.43472))
            path_height(ops, (547, 562, 577, 672, 687)[i],
                        datum(group, "power") * (15.941333333 if i < 3 else 7.1736))
    elif fig == "fig17":
        block_arrows = (
            (343, 354, 359, 546, 558), (390, 398, 403, 564, 575),
            (434, 442, 447, 581, 592), (478, 486, 491, 598, 609),
        )
        vs_arrows = (
            (990, 1000, 1005, 1213, 1225), (1036, 1044, 1049, 1231, 1242),
            (1080, 1088, 1093, 1248, 1259), (1124, 1132, 1137, 1265, 1276),
        )
        for i, group in enumerate(PREDICTION):
            block = datum(group, "block/+AMBS")
            path_height(ops, 182 + 18 * i, datum(group, "block/Baseline") * 47.896)
            path_height(ops, 759 + 18 * i, datum(group, "vs/Baseline") * 47.896)
            path_height(ops, 831 + 18 * i, datum(group, "vs/+S&C") * 47.896)
            crtf = datum(group, "vs/+CRTF")
            for val, bar, arrow in ((block, 254 + 18 * i, block_arrows[i]),
                                     (crtf, 903 + 18 * i, vs_arrows[i])):
                height = val * 47.896
                delta = height - float(ops[bar + 2][0][1])
                path_height(ops, bar, height)
                bottom, curve_start, tip, label_box, label = arrow
                curve = curve_start + 1
                if ops[curve - 2][1] != b"cm":
                    raise ValueError("Could not locate annotation shaft")
                for j in (bottom, curve - 2, tip):
                    put(ops, j, 5, float(ops[j][0][5]) + delta, b"cm")
                for j in (1, 3, 5):
                    put(ops, curve, j, float(ops[curve][0][j]) - (j + 1) / 6 * delta, b"c")
                put(ops, label_box, 5, float(ops[label_box][0][5]) + delta / 2, b"cm")
                put(ops, label, 5, float(ops[label][0][5]) + delta / 2, b"Tm")
                ops[label + 1][0][0] = ByteStringObject(f"{(val - 1) * 100:.1f}%".encode("utf-16be"))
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

