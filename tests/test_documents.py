"""Text extraction from files attached to a chat."""
import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import documents

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def package(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def pdf(text):
    """A one-page PDF with the given ASCII text (none for a scan)."""
    stream = b'BT /F1 18 Tf 20 100 Td (' + text.encode() + b') Tj ET' if text else b''
    objects = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
               b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>',
               b'<</Length %d>>stream\n%s\nendstream' % (len(stream), stream),
               b'<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>']
    out, offsets = b'%PDF-1.4\n', []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b'%d 0 obj\n%s\nendobj\n' % (number, body)
    start = len(out)
    out += b'xref\n0 6\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % o for o in offsets)
    return out + b'trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF' % start


class Documents(unittest.TestCase):
    def test_word_keeps_paragraphs_and_tables(self):
        raw = package({'word/document.xml': f'<w:document {W}><w:body><w:p><w:r><w:t>标题</w:t></w:r></w:p>'
                       '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>甲</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>乙</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
                       '</w:body></w:document>'})
        text = documents.extract('报告.docx', raw)['text']
        self.assertIn('标题', text)
        row = next(line for line in text.splitlines() if '甲' in line)
        self.assertIn('乙', row)

    def test_excel_resolves_shared_strings_and_sheet_names(self):
        raw = package({
            'xl/workbook.xml': f'<workbook {S} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="销售" sheetId="1" r:id="rId1"/></sheets></workbook>',
            'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="x"/></Relationships>',
            'xl/sharedStrings.xml': f'<sst {S}><si><t>城市</t></si></sst>',
            'xl/worksheets/sheet1.xml': f'<worksheet {S}><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1"><v>12.5</v></c></row></sheetData></worksheet>'})
        result = documents.extract('a.xlsx', raw)
        self.assertIn('销售', result['text'])
        self.assertIn('城市', result['text'])
        self.assertIn('12.5', result['text'])
        self.assertEqual(result['sheets'], 1)

    def test_slides_stay_in_order(self):
        slide = lambda text: f'<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" {A}><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>'
        raw = package({'ppt/slides/slide10.xml': slide('last'), 'ppt/slides/slide2.xml': slide('middle'), 'ppt/slides/slide1.xml': slide('first')})
        text = documents.extract('a.pptx', raw)['text']
        self.assertLess(text.index('first'), text.index('middle'))
        self.assertLess(text.index('middle'), text.index('last'))

    def test_plain_text_in_common_chinese_encodings(self):
        for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'gb18030'):
            self.assertEqual(documents.extract('笔记.txt', '中文内容，第二行'.encode(encoding))['text'].strip(), '中文内容，第二行')
        self.assertIn('def f', documents.extract('../../x/main.py', b'def f(): pass')['text'])
        self.assertNotIn('/', documents.extract('../../x/main.py', b'def f(): pass')['name'])

    @unittest.skipUnless(__import__('importlib').util.find_spec('pypdf'), 'pypdf is not installed')
    def test_pdf_text_and_scans(self):
        result = documents.extract('a.pdf', pdf('Hello PDF'))
        self.assertIn('Hello PDF', result['text'])
        self.assertEqual(result['pages'], 1)
        with self.assertRaises(documents.DocumentError):
            documents.extract('scan.pdf', pdf(''))

    def test_unreadable_files_are_explained(self):
        for name, raw in (('old.doc', b'\xd0\xcf\x11\xe0' + b'\0' * 50), ('a.zip', package({'a': 'b'})), ('film.mp4', b'\0' * 100),
                          ('broken.docx', b'not a zip'), ('empty.txt', b''), ('noise.bin', bytes(range(256)) * 20)):
            with self.assertRaises(documents.DocumentError, msg=name) as caught:
                documents.extract(name, raw)
            self.assertTrue(str(caught.exception))

    def test_hostile_xml_and_oversized_members_are_refused(self):
        bomb = f'<!DOCTYPE x [<!ENTITY a "aaaa">]><w:document {W}><w:body><w:p><w:r><w:t>&a;</w:t></w:r></w:p></w:body></w:document>'
        with self.assertRaises(documents.DocumentError):
            documents.extract('a.docx', package({'word/document.xml': bomb}))
        limit = documents.MAX_MEMBER_BYTES
        documents.MAX_MEMBER_BYTES = 1000
        try:
            with self.assertRaises(documents.DocumentError):
                documents.extract('a.docx', package({'word/document.xml': f'<w:document {W}>' + ' ' * 5000 + '</w:document>'}))
        finally:
            documents.MAX_MEMBER_BYTES = limit

    def test_long_text_is_cut_and_says_so(self):
        limit = documents.MAX_TEXT_CHARS
        documents.MAX_TEXT_CHARS = 100
        try:
            result = documents.extract('a.txt', b'x' * 500)
        finally:
            documents.MAX_TEXT_CHARS = limit
        self.assertTrue(result['truncated'])
        self.assertLessEqual(len(result['text']), 100)


if __name__ == '__main__':
    unittest.main()
