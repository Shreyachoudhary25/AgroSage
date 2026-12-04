"""Shared test helpers (pytest loads this file automatically).

A "fixture" is a helper pytest hands to any test that names it as a parameter.
"""

import re
import zlib

import numpy as np
import pytest


def _write_pdf(path, pages):
    """Write a tiny but valid PDF with one line of text per page.

    Building the file by hand keeps the tests free of extra dependencies and
    of binary sample files in the repository.
    """
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET" if text else ""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")

    xref_position = len(data)
    data += f"xref\n0 {len(objects) + 1}\n".encode()
    data += b"0000000000 65535 f \n"
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode()
    data += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode()

    path.write_bytes(data)
    return path


@pytest.fixture
def make_pdf():
    """Returns a function: make_pdf(path, ["page 1 text", "page 2 text"])."""
    return _write_pdf


class FakeEmbedder:
    """A stand-in for the real embedding model: instant and needs no download.

    It counts words into a fixed-size vector, so texts that share words get
    similar vectors. That is enough to test search without real AI.
    """

    dimension = 256

    def embed(self, texts):
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            length = np.linalg.norm(vectors[row])
            if length:
                vectors[row] /= length
        return vectors


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
