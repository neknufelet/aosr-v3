"""畫面腳本（.js）跟考卷的關係：腳本定義的全域名字，被哪些考卷在瀏覽器裡直接呼叫或改寫。

只剖到夠用：拿掉註解與引號字串後看名字的位置。看不準的寧可多算一支考卷，不當成沒關係。
"""
from __future__ import annotations

import re

NAME = r'[A-Za-z_$][\w$]*'
# 考卷交給瀏覽器執行的那幾種呼叫：裡面的字串一定是程式。
BROWSER_CALLS = frozenset({'evaluate', 'evaluate_handle', 'evaluate_all', 'wait_for_function', 'add_init_script',
                           'eval_on_selector', 'eval_on_selector_all', 'add_script_tag'})
LOOKS_LIKE_CODE = re.compile(rf'=>|(?<![:\w$-]){NAME}\(|\s=\s|;')
PYTHON_CODE = re.compile(r'^\s*(?:import|from) \w', re.M)
# 整串就是一個大小寫相間的名字（``"sendToSearch"``）：考卷常先列名字再組成呼叫。
CAMEL_NAME = re.compile(r'[a-z_$][\w$]*[A-Z][\w$]*')
# 整段包在 (() => { … })() 裡的宣告外面看不到，只有掛上 window 的才算。
WRAPPED = re.compile(r'^\((?:async )?(?:\(\) => |function ?\(\) ?)\{.*?^\}\)\(\);?', re.S | re.M)
CONTINUES = re.compile(r'\s*[,.?:+\-*/|&=]')


def _quoted(source: str, start: int) -> int:
    """引號字串的下一格。"""
    at = start + 1
    while at < len(source) and source[at] not in (source[start], '\n'):
        at += 2 if source[at] == '\\' else 1
    return at + 1


def _template(source: str, at: int) -> int:
    """樣板字串從 ``at`` 往後，停在結尾的反引號或下一個 ``${``。"""
    while at < len(source) and source[at] != '`' and not source.startswith('${', at):
        at += 2 if source[at] == '\\' else 1
    return at


def bare(source: str) -> str:
    """拿掉註解與引號字串；樣板字串只留 ``${…}`` 裡的程式。"""
    out: list[str] = []
    holes: list[int] = []
    depth = at = 0
    while at < len(source):
        char = source[at]
        if source.startswith(('//', '/*'), at):
            end = source.find('\n' if source[at + 1] == '/' else '*/', at)
            at = len(source) if end < 0 else end + (0 if source[at + 1] == '/' else 2)
            out.append(' ')
        elif char in '\'"':
            at = _quoted(source, at)
            out.append('""')
        elif char == '`' or (char == '}' and holes and holes[-1] == depth):
            if char == '}':
                holes.pop()
            at = _template(source, at + 1)
            if source.startswith('${', at):
                holes.append(depth)
                at += 1
            out.append('"";')
            at += 1
        else:
            depth += (char == '{') - (char == '}')
            out.append(char)
            at += 1
    return ''.join(out)


def _pattern(text: str, start: int) -> int:
    """解構那一段的結尾。"""
    depth = 0
    for at in range(start, len(text)):
        depth += (text[at] in '[{') - (text[at] in ']}')
        if depth == 0:
            return at + 1
    return len(text)


def _unpacked(part: str) -> set[str]:
    """解構或參數裡真的宣告的名字：``{a: b}`` 是 b，``{a}`` 是 a。"""
    return {found[1] for found in re.finditer(rf'({NAME})\s*(:)?', part) if not found[2]}


def _declared(text: str, at: int) -> set[str]:
    """``const``／``let``／``var`` 後面宣告的名字，含一行多個與解構。"""
    names: set[str] = set()
    depth, wanted = 0, True
    while at < len(text):
        char = text[at]
        if wanted and depth == 0 and char in '[{':
            end = _pattern(text, at)
            names |= _unpacked(text[at:end])
            at, wanted = end, False
            continue
        if wanted and depth == 0 and (found := re.match(NAME, text[at:])):
            names.add(found[0])
            at, wanted = at + len(found[0]), False
            continue
        depth += (char in '([{') - (char in ')]}')
        if depth < 0 or depth == 0 and char == ';':
            break
        if depth == 0 and char == ',':
            wanted = True
        elif depth == 0 and char == '\n' and not wanted and not CONTINUES.match(text, at + 1) \
                and not text[:at].rstrip().endswith(('=', '(', '?', ':', '+', '&', '|', '>')):
            break
        at += 1
    return names


def global_names(source: str) -> set[str]:
    """這支腳本放到整頁上的名字：頂格宣告的，加掛上 window 的。"""
    text = bare(source)
    names = set(re.findall(rf'\b(?:window|globalThis)\.({NAME})\s*=(?!=)', text))
    for found in re.finditer(r'Object\.assign\((?:window|globalThis),\s*\{([^}]*)\}', text):
        names |= set(re.findall(rf'({NAME})\s*(?=[,:]|$)', found[1]))
    top = WRAPPED.sub('', text)
    names |= set(re.findall(rf'^(?:(?:async )?function\*? ?|class )({NAME})', top, re.M))
    for found in re.finditer(r'^(?:const|let|var)\s', top, re.M):
        names |= _declared(top, found.end())
    return names


def _local(text: str) -> set[str]:
    """片段自己宣告的名字與參數，不是頁面上的那一個。"""
    names = set(re.findall(rf'\b(?:function\*?|class)\s+({NAME})', text)) | set(re.findall(rf'({NAME})\s*=>', text))
    for found in re.finditer(r'\b(?:const|let|var)\s', text):
        names |= _declared(text, found.end())
    for found in re.finditer(r'\(((?:[^()]|\([^()]*\))*)\)\s*(=>|\{)', text):
        if found[2] == '=>' or re.search(rf'\b(?:function\*?(?:\s+{NAME})?|catch)\s*$', text[:found.start()]):
            for part in found[1].split(','):
                names |= _unpacked(part.split('=')[0])
    return names


def page_names(snippet: str) -> set[str]:
    """片段直接用到的頁面名字：不算屬性、物件的鍵、片段自己宣告的，``window.x`` 算 x。"""
    if CAMEL_NAME.fullmatch(snippet):
        return {snippet}
    text = bare(snippet)
    local = _local(text)
    names: set[str] = set()
    for found in re.finditer(NAME, text):
        before, after = text[:found.start()].rstrip(), text[found.end():].lstrip()
        if text[:found.start()].endswith('\\') or found[0] == '$' and not after.startswith('('):
            continue  # 正規式裡的 \s、結尾錨點 $
        if before.endswith('.') and not before.endswith('...'):
            if re.search(r'\b(?:window|globalThis)\??\.$', before):
                names.add(found[0])
        elif not (after.startswith(':') and before[-1:] in {'{', ','}) and found[0] not in local:
            names.add(found[0])
    return names


def is_snippet(text: str, *, run: bool) -> bool:
    """這個字串是不是給瀏覽器的程式；``run`` 是它直接寫在執行呼叫裡。"""
    return run or bool(CAMEL_NAME.fullmatch(text) or LOOKS_LIKE_CODE.search(text) and not PYTHON_CODE.search(text))
