"""Render one-page figures with the installed PDFium package."""
import struct
import zlib

import pypdfium2 as pdfium


def png(pdf, dst):
    with pdfium.PdfDocument(str(pdf)) as document:
        page = document[0]
        bitmap = page.render(scale=2000 / max(page.get_size()),
                             force_bitmap_format=pdfium.raw.FPDFBitmap_BGR, rev_byteorder=True)
        pixels = memoryview(bitmap.buffer).cast("B")
        rgb = b"".join(b"\x00" + pixels[y * bitmap.stride:y * bitmap.stride + 3 * bitmap.width].tobytes()
                       for y in range(bitmap.height))

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        dst.write_bytes(b"\x89PNG\r\n\x1a\n" +
                        chunk(b"IHDR", struct.pack(">IIBBBBB", bitmap.width, bitmap.height, 8, 2, 0, 0, 0)) +
                        chunk(b"IDAT", zlib.compress(rgb)) + chunk(b"IEND", b""))
