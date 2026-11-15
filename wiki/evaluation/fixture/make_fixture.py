"""Deterministically build the LLM Wiki Thai evaluation fixture PDF.

This is a *self-authored* synthetic paper (the "SEA-LEX" benchmark) written in
Thai, one topic per physical page, so each page maps to exactly one indexed
chunk and every label in ``thai_dataset.json`` can be verified against the exact
page. The document is small and stable: given the same Tahoma font it produces a
byte-identical PDF, which is committed so a fresh clone can reproduce the
baseline without network access.

Run from the repository root:

    .\\wiki\\.venv\\Scripts\\python.exe -m wiki.evaluation.fixture.make_fixture
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

# Each (title, body) becomes one physical PDF page. Kept short so that, after
# ingestion, every page is a single chunk (chunk_size is 1000 chars).
PAGES: list[tuple[str, str]] = [
    (
        "บทคัดย่อ",
        "SEA-LEX เป็นเบนช์มาร์กสำหรับประเมินโมเดลภาษาหลายภาษาในภูมิภาคเอเชียตะวันออกเฉียงใต้ "
        "ครอบคลุม 12 ภาษา และ 5 งาน ได้แก่ การแปล การสรุปความ ความรู้ภาษา การให้เหตุผล และการสร้างข้อความ",
    ),
    (
        "บทนำ",
        "บทนำ งานนี้นำเสนอ SEA-LEX ซึ่งออกแบบมาเพื่อวัดความสามารถของโมเดลภาษาขนาดใหญ่ในบริบทหลายภาษา "
        "โดยเน้นภาษาที่มีข้อมูลน้อย และให้ชุดการประเมินที่สอดคล้องกันทุกภาษา",
    ),
    (
        "ภาษาและการแบ่งกลุ่ม",
        "ภาษาและการแบ่งกลุ่ม SEA-LEX แบ่ง 12 ภาษาออกเป็นสองกลุ่ม "
        "กลุ่มทรัพยากรสูง ได้แก่ ไทย อังกฤษ และอินโดนีเซีย "
        "กลุ่มทรัพยากรต่ำ 9 ภาษา ได้แก่ เมียนมา เขมร ลาว มาเลเซีย บรูไน ฟิลิปปินส์ เวียดนาม ชวา และบาหลี",
    ),
    (
        "สถาปัตยกรรม",
        "สถาปัตยกรรม ระบบการประเมินใช้สองขั้นตอน "
        "ขั้นตอนแรกเลือก passages ที่เกี่ยวข้องด้วยเวกเตอร์ "
        "ขั้นตอนที่สองจัดอันดับแบบสองขั้นและผสานผลลัพธ์ (fusion) ก่อนส่งให้โมเดลตอบ",
    ),
    (
        "ผลการทดลอง",
        "ผลการทดลอง SEA-LEX รายงานค่า recall เท่ากับ 0.84 และ precision เท่ากับ 0.79 สำหรับโมเดลขนาด 7B "
        "โดยโมเดลขนาดใหญ่ให้คะแนนสูงกว่าในภาษาทรัพยากรต่ำ",
    ),
    (
        "บทสรุป",
        "บทสรุป งานนี้เสนอ SEA-LEX เป็นชุดประเมินหลายภาษา ครอบคลุม 12 ภาษา 5 งาน "
        "ข้อจำกัดคือยังไม่มีภาษาถิ่น และการประเมินคำตอบเชิงความหมายต้องทำโดยมนุษย์",
    ),
]

FONT_PATH = "C:/Windows/Fonts/tahoma.ttf"
FONT_FAMILY = "Tahoma"
CREATION_DATE = datetime(2026, 1, 1, 0, 0, 0)


def build_pdf() -> bytes:
    import io

    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_creation_date(CREATION_DATE)
    pdf.set_title("SEA-LEX (Thai evaluation fixture)")
    pdf.set_author("wiki evaluation")
    pdf.add_font(FONT_FAMILY, "", FONT_PATH)
    for index, (title, body) in enumerate(PAGES):
        pdf.add_page()
        pdf.set_font(FONT_FAMILY, size=12)
        pdf.multi_cell(0, 9, f"{title} {body}")
    buffer = io.BytesIO()
    pdf.output(buffer)
    return buffer.getvalue()


def main() -> int:
    out_path = Path(__file__).resolve().parent / "sea_lex_paper.pdf"
    data = build_pdf()
    out_path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"Wrote {out_path} ({len(data)} bytes)")
    print(f"SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
