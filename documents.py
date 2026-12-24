"""Text extraction for files attached to a chat.

Everything runs on this machine: the page posts the raw file, the text comes
back and is sent to the model as part of the message. Office files are read
with the standard library; only PDF needs a (pure Python) package.
"""
import io
import re
import zipfile
from xml.etree import ElementTree

MAX_FILE_BYTES = 40 * 1024 * 1024
# A little under llm_session.MAX_PROMPT_CHARS, leaving room for the question.
MAX_TEXT_CHARS = 4_000_000
# Limits for one unpacked archive member and for all members read together.
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_UNPACKED_BYTES = 192 * 1024 * 1024
MAX_CELLS = 400_000

LEGACY = {'doc': 'docx', 'xls': 'xlsx', 'ppt': 'pptx'}
MEDIA = {'zip', 'rar', '7z', 'gz', 'tar', 'exe', 'dll', 'apk', 'dmg', 'iso', 'bin', 'mp3', 'wav', 'm4a', 'flac', 'mp4', 'mov',
         'avi', 'mkv', 'gif', 'bmp', 'tif', 'tiff', 'heic', 'psd', 'gguf', 'safetensors', 'sqlite', 'db'}


class DocumentError(ValueError):
    """A message for the user; it never contains file contents."""


def extension(name):
    match = re.search(r'\.([A-Za-z0-9]{1,12})$', name or '')
    return match.group(1).lower() if match else ''


def clean_name(name):
    """The base name only, safe to show and to put in the prompt."""
    name = re.sub(r'[\x00-\x1f<>"]', '', str(name or '')).replace('\\', '/').rsplit('/', 1)[-1].strip()
    return name[-160:] or 'file'


def _local(tag):
    return tag.rsplit('}', 1)[-1] if isinstance(tag, str) else ''


class _Archive:
    """A zip-based document with bounded unpacking."""
    def __init__(self, raw):
        try:
            self.zip = zipfile.ZipFile(io.BytesIO(raw))
        except (zipfile.BadZipFile, ValueError, OSError):
            raise DocumentError('文件已损坏，或扩展名与内容不符。') from None
        self.names = set(self.zip.namelist())
        self.budget = MAX_UNPACKED_BYTES

    def read(self, name):
        limit = min(MAX_MEMBER_BYTES, self.budget)
        try:
            with self.zip.open(name) as member:
                data = member.read(limit + 1)
        except RuntimeError:
            raise DocumentError('文件有密码保护，请先去除密码。') from None
        except (KeyError, zipfile.BadZipFile, NotImplementedError, OSError, EOFError):
            raise DocumentError('文件已损坏，或扩展名与内容不符。') from None
        except Exception:  # zlib.error has no common base with the above
            raise DocumentError('文件已损坏，或扩展名与内容不符。') from None
        if len(data) > limit:
            raise DocumentError('文件解压后过大，无法读取。')
        self.budget -= len(data)
        return data

    def xml(self, name):
        data = self.read(name)
        # Office XML never declares entities; refuse them instead of expanding.
        if b'<!DOCTYPE' in data[:4096] or b'<!ENTITY' in data:
            raise DocumentError('文件包含不支持的 XML 声明。')
        try:
            return ElementTree.fromstring(data)
        except ElementTree.ParseError:
            raise DocumentError('文件已损坏，或扩展名与内容不符。') from None

    def numbered(self, pattern):
        found = [(int(match.group(1)), name) for name in self.names for match in [re.fullmatch(pattern, name)] if match]
        return [name for _, name in sorted(found)]


def _paragraph(node):
    parts = []
    for child in node.iter():
        tag = _local(child.tag)
        if tag == 't':
            parts.append(child.text or '')
        elif tag == 'tab':
            parts.append('\t')
        elif tag in ('br', 'cr'):
            parts.append('\n')
    return ''.join(parts)


def _docx_blocks(node, out):
    for child in node:
        tag = _local(child.tag)
        if tag == 'p':
            out.append(_paragraph(child))
        elif tag == 'tbl':
            for row in child:
                if _local(row.tag) != 'tr':
                    continue
                cells = []
                for cell in row:
                    if _local(cell.tag) == 'tc':
                        inner = []
                        _docx_blocks(cell, inner)
                        cells.append(' '.join(' '.join(inner).split()))
                out.append(' | '.join(cells))
            out.append('')
        elif tag in ('sdt', 'sdtContent', 'body', 'ins', 'customXml', 'smartTag'):
            _docx_blocks(child, out)


def _docx(raw):
    archive = _Archive(raw)
    out = []
    _docx_blocks(archive.xml('word/document.xml'), out)
    for name in ('word/footnotes.xml', 'word/endnotes.xml'):
        if name in archive.names:
            notes = [text for text in (_paragraph(p) for p in archive.xml(name).iter() if _local(p.tag) == 'p') if text.strip()]
            if notes:
                out += ['', '[注释]'] + notes
    return '\n'.join(out), {}


def _pptx(raw):
    archive = _Archive(raw)
    slides = archive.numbered(r'ppt/slides/slide(\d+)\.xml')
    if not slides:
        raise DocumentError('文件已损坏，或扩展名与内容不符。')
    out = []
    for index, name in enumerate(slides, 1):
        lines = [text for text in (_paragraph(p) for p in archive.xml(name).iter() if _local(p.tag) == 'p') if text.strip()]
        out.append('## 第 %d 页\n%s' % (index, '\n'.join(lines)))
    return '\n\n'.join(out), {'pages': len(slides)}


def _column(reference):
    value = 0
    for letter in re.match(r'[A-Z]*', reference or '').group(0)[:3]:
        value = value * 26 + ord(letter) - 64
    return value


def _xlsx(raw):
    archive = _Archive(raw)
    shared = []
    if 'xl/sharedStrings.xml' in archive.names:
        for item in archive.xml('xl/sharedStrings.xml'):
            # Skip phonetic guides (rPh), which repeat the text.
            shared.append(''.join(t.text or '' for run in item if _local(run.tag) in ('t', 'r')
                                  for t in run.iter() if _local(t.tag) == 't'))
    titles = {}
    if 'xl/workbook.xml' in archive.names:
        links = {}
        if 'xl/_rels/workbook.xml.rels' in archive.names:
            for link in archive.xml('xl/_rels/workbook.xml.rels'):
                links[link.get('Id')] = 'xl/' + (link.get('Target') or '').replace('/xl/', '').lstrip('/')
        for sheet in archive.xml('xl/workbook.xml').iter():
            if _local(sheet.tag) == 'sheet':
                ident = next((value for key, value in sheet.attrib.items() if _local(key) == 'id'), None)
                titles[links.get(ident)] = sheet.get('name')
    order = [name for name in titles if name in archive.names] or archive.numbered(r'xl/worksheets/sheet(\d+)\.xml')
    out, cells = [], 0
    for name in order:
        rows = []
        for row in archive.xml(name).iter():
            if _local(row.tag) != 'row':
                continue
            values, column = [], 0
            for cell in row:
                if _local(cell.tag) != 'c':
                    continue
                cells += 1
                position = _column(cell.get('r')) or column + 1
                # Keep columns aligned, without padding far-away cells.
                values += [''] * min(position - column - 1, 50)
                column = position
                kind, value = cell.get('t'), ''
                for part in cell:
                    if _local(part.tag) == 'v':
                        value = part.text or ''
                    elif _local(part.tag) == 'is':
                        value = ''.join(t.text or '' for t in part.iter() if _local(t.tag) == 't')
                if kind == 's' and value.isdigit() and int(value) < len(shared):
                    value = shared[int(value)]
                elif kind == 'b':
                    value = 'TRUE' if value == '1' else 'FALSE'
                values.append(value.replace('\t', ' ').replace('\n', ' '))
            if any(values):
                rows.append('\t'.join(values).rstrip('\t'))
            if cells > MAX_CELLS:
                raise DocumentError('表格过大（超过 %d 万个单元格），请拆分后上传。' % (MAX_CELLS // 10000))
        out.append('## 工作表：%s\n%s' % (titles.get(name) or name.rsplit('/', 1)[-1], '\n'.join(rows)))
    return '\n\n'.join(out), {'sheets': len(order)}


def _opendocument(raw):
    archive = _Archive(raw)
    out = []
    for node in archive.xml('content.xml').iter():
        if _local(node.tag) in ('p', 'h'):
            text = ''.join(node.itertext())
            if text.strip():
                out.append(text)
    return '\n'.join(out), {}


def _strip_html(text):
    from html import unescape
    text = re.sub(r'(?is)<(script|style|head)\b.*?</\1\s*>', ' ', text)
    text = re.sub(r'(?i)<(br|/p|/div|/h[1-6]|/li|/tr)\b[^>]*>', '\n', text)
    return unescape(re.sub(r'<[^>]+>', '', text))


def _epub(raw):
    archive = _Archive(raw)
    chapters = sorted(name for name in archive.names if re.search(r'\.x?html?$', name, re.I))
    if not chapters:
        raise DocumentError('这本电子书里没有可读取的文字。')
    return '\n\n'.join(_strip_html(_decode(archive.read(name))).strip() for name in chapters), {'pages': len(chapters)}


def _pdf(raw):
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise DocumentError('缺少 PDF 组件，请重新启动程序完成更新。') from None
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(''):
            raise DocumentError('PDF 有密码保护，请先去除密码。')
        pages, total = [], 0
        for page in reader.pages:
            text = (page.extract_text() or '').strip()
            pages.append(text)
            total += len(text)
            if total > MAX_TEXT_CHARS:
                break
        count = len(reader.pages)
    except DocumentError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, IndexError, NotImplementedError, OSError, RecursionError, ImportError):
        # Malformed or AES-protected files; the parser's text is not for users.
        raise DocumentError('无法读取这个 PDF，可能已损坏或加密。') from None
    if not any(pages):
        raise DocumentError('这个 PDF 没有文字层（可能是扫描件）。请把页面存成图片，用支持图片的模型读取。')
    return '\n\n'.join('[第 %d 页]\n%s' % (index, text) for index, text in enumerate(pages, 1) if text), {'pages': count}


def _decode(raw):
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16', 'replace')
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode('latin-1')


def _plain(raw):
    # Text has no NUL bytes; UTF-16 without a mark is rare enough to refuse.
    if b'\x00' in raw[:8192] and not raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        raise DocumentError('这种文件不是文本，暂不支持读取。')
    text = _decode(raw)
    sample = text[:4096]
    if sample and sum(ch < ' ' and ch not in '\t\n\r\f\x1b' for ch in sample) > len(sample) // 20:
        raise DocumentError('这种文件不是文本，暂不支持读取。')
    return text, {}


READERS = {'docx': _docx, 'docm': _docx, 'pptx': _pptx, 'pptm': _pptx, 'xlsx': _xlsx, 'xlsm': _xlsx, 'pdf': _pdf,
           'odt': _opendocument, 'ods': _opendocument, 'odp': _opendocument, 'epub': _epub}


def extract(name, raw):
    """Return {'name','text','chars','truncated', ...} for one attached file."""
    name = clean_name(name)
    kind = extension(name)
    if not raw:
        raise DocumentError('文件是空的。')
    if len(raw) > MAX_FILE_BYTES:
        raise DocumentError('文件不能超过 %d MB。' % (MAX_FILE_BYTES // 2**20))
    if kind in LEGACY:
        raise DocumentError('旧版 .%s 格式无法读取，请另存为 .%s 后再上传。' % (kind, LEGACY[kind]))
    if kind in MEDIA:
        raise DocumentError('暂不支持 .%s 文件。可上传 PDF、Word、Excel、PPT、文本和代码。' % kind)
    reader = READERS.get(kind) or (_pdf if raw.startswith(b'%PDF-') else _plain)
    text, details = reader(raw)
    text = re.sub(r'\n{4,}', '\n\n\n', text.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '')).strip()
    if not text:
        raise DocumentError('没有从文件中读到文字。')
    truncated = len(text) > MAX_TEXT_CHARS
    text = text[:MAX_TEXT_CHARS]
    return dict(details, name=name, text=text, chars=len(text), truncated=truncated)
