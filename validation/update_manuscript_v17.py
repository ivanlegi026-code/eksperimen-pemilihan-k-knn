"""Buat naskah v17 dari v16 dengan koreksi angka Wilcoxon, F1, dan pembulatan.

Penggantian dilakukan pada node <w:t> berdasarkan indeksnya (urutan node), sehingga
struktur XML, gaya, dan format Word tidak berubah. Setiap nilai lama wajib ditemukan
tepat satu kali di node yang dimaksud.
"""
from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

SRC = Path(r"D:\SMESTER 5\Design experiment\REVISI\Hasil_Revisi_JAMASTIKA"
           r"\Naskah_Revisi_JAMASTIKA_v16_bias_pemilihan_k.docx")
DST = SRC.with_name("Naskah_Revisi_JAMASTIKA_v17_wilcoxon_fix.docx")

# (indeks node <w:t>, teks lama, teks baru)
REPLACEMENTS = [
    # Wilcoxon: lima baris Tabel 5 yang berubah (W, p mentah, p terkoreksi)
    (1259, "3,5", "2,5"),
    (1260, "0,02344", "0,01953"),
    (1261, "0,2109", "0,1758"),
    (1272, "0,03516", "0,04688"),
    (1273, "0,3164", "0,4219"),
    (1289, "14,5", "14,0"),
    (1290, "0,20117", "0,17773"),
    (1296, "0,37500", "0,40625"),
    (1310, "22,5", "23,0"),
    (1311, "0,64258", "0,69922"),
    # Metode dan catatan Tabel 5: bulatkan selisih, bukan deret rata-rata
    (800, "Rata-rata akurasi per pengulangan dibulatkan ke 10 desimal sebelum uji peringkat",
          "Selisih rata-rata akurasi per pengulangan dihitung dari nilai mentah lalu dibulatkan "
          "ke 10 desimal sebelum uji peringkat"),
    (1360, "akurasi dibulatkan ke 10 desimal sebelum uji",
           "selisih akurasi dihitung dari nilai mentah lalu dibulatkan ke 10 desimal sebelum uji"),
    # Selisih pembulatan narasi
    (1056, "0,54 poin", "0,53 poin"),
    (1419, "0,03 poin", "0,04 poin"),
    (1461, "0,03 poin", "0,04 poin"),
    (1883, "0,03 poin", "0,04 poin"),
    # Tabel 6 (F1) dan narasinya
    (1558, "+2,12", "+2,13"),
    (1562, "+1,25", "+1,26"),
    (1570, "(2,12 poin)", "(2,13 poin)"),
    (1572, "(1,25 poin)", "(1,26 poin)"),
    (2004, "(2,12 poin)", "(2,13 poin)"),
    # P aproksimasi normal yang dikutip di teks (tie handling berubah)
    (1452, "0,00758", "0,00737"),
    (1454, "0,00726", "0,00691"),
    (1458, "0,068 dan 0,065", "0,066 dan 0,062"),
]

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
TEXT_RE = re.compile(rb"<w:t(?:\s[^>]*)?>.*?</w:t>", re.S)


def main() -> None:
    with zipfile.ZipFile(SRC) as z:
        xml = z.read("word/document.xml")

    # Pastikan jumlah node <w:t> menurut regex sama dengan ElementTree.
    n_re = len(TEXT_RE.findall(xml))
    n_et = len(ET.fromstring(xml).findall(".//w:t", NS))
    assert n_re == n_et, (n_re, n_et)

    matches = list(TEXT_RE.finditer(xml))
    original_texts = [t.text or "" for t in ET.fromstring(xml).findall(".//w:t", NS)]
    expected: dict[int, str] = {}
    # Proses dari indeks terbesar agar offset byte tidak bergeser.
    for idx, old, new in sorted(REPLACEMENTS, reverse=True):
        m = matches[idx]
        block = m.group()
        old_b, new_b = old.encode(), new.encode()
        assert block.count(old_b) == 1, (idx, old, block)
        expected[idx] = original_texts[idx].replace(old, new, 1)
        xml = xml[:m.start()] + block.replace(old_b, new_b, 1) + xml[m.end():]

    # Verifikasi per node: hanya node yang dimaksud yang berubah, dengan teks yang benar.
    new_texts = [t.text or "" for t in ET.fromstring(xml).findall(".//w:t", NS)]
    for idx, want in expected.items():
        assert new_texts[idx] == want, (idx, new_texts[idx], want)
    for idx, old, new in REPLACEMENTS:
        assert new in new_texts[idx], (idx, new, new_texts[idx])

    tmp = DST.with_suffix(".tmp.docx")
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(tmp, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "word/document.xml":
                data = xml
            zout.writestr(info, data)
    shutil.move(tmp, DST)
    print("Tersimpan:", DST)


if __name__ == "__main__":
    main()
