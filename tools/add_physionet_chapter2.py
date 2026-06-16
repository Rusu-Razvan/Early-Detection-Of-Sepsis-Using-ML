from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET


NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ET.register_namespace("w", NS["w"])


def qn(tag: str) -> str:
    prefix, name = tag.split(":")
    return f"{{{NS[prefix]}}}{name}"


def paragraph_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.findall(".//w:t", NS))


def set_paragraph_text(p: ET.Element, text: str) -> None:
    runs = p.findall(".//w:t", NS)
    if not runs:
        r = ET.SubElement(p, qn("w:r"))
        t = ET.SubElement(r, qn("w:t"))
        t.text = text
        return
    runs[0].text = text
    for t in runs[1:]:
        t.text = ""


def make_paragraph(text: str, ppr_template: ET.Element | None = None) -> ET.Element:
    p = ET.Element(qn("w:p"))
    if ppr_template is not None:
        p.append(copy.deepcopy(ppr_template))
    r = ET.SubElement(p, qn("w:r"))
    t = ET.SubElement(r, qn("w:t"))
    t.text = text
    return p


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: add_physionet_chapter2.py <docx-path>", file=sys.stderr)
        return 2

    docx_path = Path(sys.argv[1])
    backup_path = docx_path.with_name(
        f"{docx_path.stem}.backup_physionet_{datetime.now().strftime('%Y%m%d_%H%M%S')}{docx_path.suffix}"
    )
    shutil.copy2(docx_path, backup_path)

    with zipfile.ZipFile(docx_path, "r") as zin:
        document_xml = zin.read("word/document.xml")
        original_entries = {name: zin.read(name) for name in zin.namelist() if name != "word/document.xml"}

    root = ET.fromstring(document_xml)
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("Could not find document body")

    children = list(body)
    paragraphs = [child for child in children if child.tag == qn("w:p")]

    h21 = next((p for p in paragraphs if paragraph_text(p).strip().startswith("2.1 ")), None)
    if h21 is None:
        raise RuntimeError("Could not find section 2.1")

    h21_para_index = paragraphs.index(h21)
    if any(
        "2.2 Rolul PhysioNet/Computing in Cardiology Challenge 2019" in paragraph_text(p)
        for p in paragraphs[h21_para_index:]
    ):
        print("PhysioNet section already appears to exist in chapter 2; no changes made.")
        return 0

    h2_ppr = copy.deepcopy(h21.find("w:pPr", NS))
    body_template = next(
        (p for p in paragraphs if paragraph_text(p).strip().startswith("Predicția precoce a sepsisului")),
        None,
    )
    body_ppr = copy.deepcopy(body_template.find("w:pPr", NS)) if body_template is not None else None

    # Insert after the two body paragraphs of 2.1, right before the current 2.2 heading.
    current_h22 = next((p for p in paragraphs if paragraph_text(p).strip().startswith("2.2 ")), None)
    if current_h22 is None:
        raise RuntimeError("Could not find section 2.2 insertion point")
    insert_index = children.index(current_h22)

    new_items = [
        make_paragraph("2.2 Rolul PhysioNet/Computing in Cardiology Challenge 2019", h2_ppr),
        make_paragraph(
            "Un reper important pentru cercetările din domeniu este PhysioNet/Computing in Cardiology Challenge 2019. Această competiție a oferit un cadru comun pentru predicția timpurie a sepsisului pe baza datelor clinice, cerând participanților să genereze predicții la fiecare oră folosind doar informațiile disponibile până în acel moment. Astfel, problema a fost formulată într-un mod apropiat de practica reală: modelul nu trebuie să folosească informații din viitor, ci să estimeze riscul pe baza evoluției curente a pacientului [13].",
            body_ppr,
        ),
        make_paragraph(
            "Importanța acestei provocări constă și în faptul că a fixat explicit obiectivul predicției cu șase ore înainte de momentul clinic al sepsisului. În plus, evaluarea nu s-a bazat doar pe acuratețe, ci pe o funcție de utilitate care recompensează alertele timpurii și penalizează predicțiile întârziate sau alarmele false. Setul de date a inclus pacienți din unități de terapie intensivă, cu măsurători orare, semne vitale, rezultate de laborator și informații demografice. Din acest motiv, PhysioNet Challenge 2019 a devenit un punct de referință pentru multe lucrări ulterioare și explică de ce predicția cu o fereastră de șase ore este frecvent folosită ca obiectiv experimental [13].",
            body_ppr,
        ),
    ]

    for offset, item in enumerate(new_items):
        body.insert(insert_index + offset, item)

    # Recompute paragraphs after insertion and renumber later section headings.
    paragraphs = [child for child in list(body) if child.tag == qn("w:p")]
    renumber = {
        "2.2 ": "2.3 ",
        "2.3 ": "2.4 ",
        "2.4 ": "2.5 ",
        "2.5 ": "2.6 ",
        "2.6 ": "2.7 ",
        "2.7 ": "2.8 ",
        "2.8 ": "2.9 ",
        "2.9 ": "2.10 ",
    }
    for p in paragraphs:
        text = paragraph_text(p)
        stripped = text.strip()
        if stripped.startswith("2.2 Rolul PhysioNet"):
            continue
        for old, new in renumber.items():
            if stripped.startswith(old):
                set_paragraph_text(p, text.replace(old, new, 1))
                break

    new_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp_path = Path(tmp.name)

    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, content in original_entries.items():
                zout.writestr(name, content)
            zout.writestr("word/document.xml", new_xml)
        shutil.copy2(tmp_path, docx_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"Updated: {docx_path}")
    print(f"Backup:  {backup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
