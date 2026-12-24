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
PAIRS = {'(': ')', '[': ']', '{': '}'}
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


def _closing(text: str, start: int) -> int:
    """``start`` 那個括號配對的下一格；配不到或配錯種類（剖不準）就當它蓋不到任何東西。反斜線後那一格是正規式，不算括號。"""
    waiting: list[str] = []
    at = start
    while at < len(text):
        if text[at] == '\\':
            at += 2
            continue
        if text[at] in PAIRS:
            waiting.append(PAIRS[text[at]])
        elif text[at] in ')]}' and text[at] != waiting.pop():
            return start
        at += 1
        if not waiting:
            return at
    return start


def _body(text: str, at: int) -> int:
    """箭頭或 ``for (…)`` 後面那一塊的結尾：大括號到配對為止，否則到這一句完。看不準就停早一點，停早只會多算考卷。

    冒號一律停：分不清是箭頭外面那個三元運算的另一支，還是箭頭自己裡面的（正規式也有問號，數不準）。"""
    at += len(text[at:]) - len(text[at:].lstrip())
    if text[at:at + 1] == '{':
        return _closing(text, at)
    while at < len(text) and text[at] not in ',;:)]}\n':
        at = max(_closing(text, at), at + 1) if text[at] in '([{' else at + 1
    return at


def _around(text: str, at: int) -> tuple[int, int]:
    """``at`` 外面最近一層括號的範圍；``for (const x …)`` 連後面那一塊；不在括號裡就是整段。"""
    depth = 0
    for start in range(at - 1, -1, -1):
        if text[start - 1:start] == '\\':
            continue
        depth += (text[start] in ')]}') - (text[start] in '([{')
        if depth < 0:
            end = _closing(text, start)
            return start, _body(text, end) if text[start] == '(' and end > start else end
    return 0, len(text)


def _scopes(text: str) -> list[tuple[str, int, int]]:
    """片段自己宣告的名字與參數，各在哪一段裡有效；同一個名字出了那一段，用的就是頁面上的那一個。"""
    scopes: list[tuple[str, int, int]] = []
    for found in re.finditer(rf'\b(?:function\*?|class)\s+({NAME})', text):
        before = re.sub(r'\basync$', '', text[:found.start()].rstrip()).rstrip()
        # 開頭、大括號或分號後面是宣告，整塊看得到；其他位置是運算式，名字只在它自己裡面。
        brace = text.find('{', found.end())
        scopes.append((found[1], *(_around(text, found.start()) if before[-1:] in {'', ';', '{', '}'}
                                   else (found.start(), _closing(text, brace) if brace >= 0 else found.end()))))
    for found in re.finditer(rf'({NAME})\s*=>', text):
        scopes.append((found[1], found.start(), _body(text, found.end())))
    for found in re.finditer(r'\b(?:const|let|var)\s', text):
        scopes += [(name, *_around(text, found.start())) for name in _declared(text, found.end())]
    for found in re.finditer(r'\(((?:[^()]|\([^()]*\))*)\)\s*(=>|\{)', text):
        if found[2] == '=>' or re.search(rf'\b(?:function\*?(?:\s+{NAME})?|catch)\s*$', text[:found.start()]):
            end = _body(text, found.end()) if found[2] == '=>' else _closing(text, found.end() - 1)
            scopes += [(name, found.start(), end) for part in found[1].split(',') for name in _unpacked(part.split('=')[0])]
    return scopes


def page_names(snippet: str) -> set[str]:
    """片段直接用到的頁面名字：不算屬性、物件的鍵、片段自己宣告的，``window.x`` 算 x。"""
    if CAMEL_NAME.fullmatch(snippet):
        return {snippet}
    text = bare(snippet)
    scopes = _scopes(text)
    names: set[str] = set()
    for found in re.finditer(NAME, text):
        before, after = text[:found.start()].rstrip(), text[found.end():].lstrip()
        if text[:found.start()].endswith('\\') or found[0] == '$' and not after.startswith('('):
            continue  # 正規式裡的 \s、結尾錨點 $
        if before.endswith('.') and not before.endswith('...'):
            if re.search(r'\b(?:window|globalThis)\??\.$', before):
                names.add(found[0])
        elif not (after.startswith(':') and before[-1:] in {'{', ','}) \
                and not any(name == found[0] and start <= found.start() < end for name, start, end in scopes):
            names.add(found[0])
    return names


def is_snippet(text: str, *, run: bool) -> bool:
    """這個字串是不是給瀏覽器的程式；``run`` 是它直接寫在執行呼叫裡。"""
    return run or bool(CAMEL_NAME.fullmatch(text) or LOOKS_LIKE_CODE.search(text) and not PYTHON_CODE.search(text))
