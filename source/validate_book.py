# -*- coding: utf-8 -*-
"""全书校验：标签嵌套、锚点 id 唯一性、目录与标题一致性、禁语、代码块语言标记。"""
import io, os, re, collections, sys

P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'index.html')
s = io.open(P, encoding='utf-8').read()
try:
    base = io.open(P + '.bak-20261015', encoding='utf-8').read()
except OSError:
    base = ""
issues = []

# 1) 标题嵌套（栈校验）
TAG = (r'(h[1-6]|p|ul|ol|li|figure|table|thead|tbody|tr|td|th|blockquote|span|strong|em|pre|code'
       r'|div|a|sup|sub|svg|g|path|rect|circle|line|polyline|polygon|text|tspan|defs|marker'
       r'|lineargradient|stop|clippath|tref|use)')
VOID = ('br', 'hr', 'img')
stack = []
# 书尾自带一段阅读进度/回顶脚本，里面有 `</g` 这样的 JS 正则和字符串里的 HTML 片段，
# 会被标签扫描误认成闭合标签。<pre> 里的内容已转义，不用排除。
scan = re.sub(r"<script.*?</script>", " ", s, flags=re.S)
for m in re.finditer(r'<(/?)%s(?=[\s/>])([^>]*)>' % TAG, scan):
    closing, tag, attrs = m.group(1) == '/', m.group(2), m.group(3)
    if closing:
        if not stack or stack[-1] != tag:
            issues.append('嵌套错误：遇 </%s> 栈顶 %s @%d' % (tag, stack[-1] if stack else '空', m.start()))
            while stack and stack[-1] != tag:
                stack.pop()
            if stack:
                stack.pop()
        else:
            stack.pop()
    elif attrs.rstrip().endswith('/'):
        continue            # 自闭合标签（内联 SVG 里大量这种写法），不入栈
    else:
        stack.append(tag)
if stack:
    # 与备份对照：原书导出本身就有未闭合的 li，只有新增才算问题
    bstack = []
    bscan = re.sub(r"<script.*?</script>", " ", base, flags=re.S)
    for m in re.finditer(r'<(/?)%s(?=[\s/>])[^>]*>' % TAG, bscan):
        c2, t2 = m.group(1) == '/', m.group(2)
        if c2:
            if bstack and bstack[-1] == t2:
                bstack.pop()
            elif t2 in bstack:
                while bstack and bstack[-1] != t2:
                    bstack.pop()
                if bstack:
                    bstack.pop()
        else:
            bstack.append(t2)
    if len(stack) > len(bstack):
        issues.append('新增未闭合标签: %s（基线 %s）' % (stack[:5], bstack[:5]))
    else:
        print('注：未闭合 %s 与原书基线一致，属既有导出瑕疵' % stack[:3])

# 2) id 唯一性（所有层级）
ids = re.findall(r"<h[1-6] id='([^']*)'", s)
dup = [k for k, v in collections.Counter(ids).items() if v > 1]
if dup:
    issues.append('重复 id %d 个: %s' % (len(dup), dup[:10]))

# 3) 目录里的 href 是否都能落到真实 id
hrefs = re.findall(r"<a href='#([^']*)'", s)
idset = set(ids)
missing = [h for h in hrefs if h not in idset]
if missing:
    issues.append('目录指向不存在的锚点 %d 个: %s' % (len(missing), missing[:8]))

# 4) 禁语
for b in ['面试真题', 'p-exam', '售前最值钱', '客户追问', '一句话总结', '客户会议室', '三视角',
          '客户最关心', '拿下订单', '赢得客户', '降本增效话术']:
    if b in s:
        issues.append('禁语出现: %s' % b)

# 5) 代码块 lang 属性与空 span：与备份基线对照，只报我新增的
base_scan = re.sub(r"<script.*?</script>", " ", base, flags=re.S)
b_no_lang = len(re.findall(r'<pre(?![^>]*lang=)[^>]*>', base_scan))
b_empty_span = len(re.findall(r'<span>\s*</span>', base_scan))
n_no_lang = len(re.findall(r'<pre(?![^>]*lang=)[^>]*>', scan))
n_empty_span = len(re.findall(r'<span>\s*</span>', scan))
if n_no_lang > b_no_lang:
    issues.append('新增 %d 个 pre 缺 lang 属性（基线 %d）' % (n_no_lang - b_no_lang, b_no_lang))
if n_empty_span > b_empty_span:
    issues.append('新增 %d 个空 span（基线 %d）' % (n_empty_span - b_empty_span, b_empty_span))
print('基线对照：pre 缺 lang %d→%d｜空 span %d→%d' % (b_no_lang, n_no_lang, b_empty_span, n_empty_span))

# 6) 结构统计
plain = re.sub(r'<[^>]+>', '', scan)
stats = {
    'h2 小节': len(ids and re.findall(r"<h2 id=", s)),
    '代码块 pre': len(re.findall(r'<pre', scan)),
    '表格': len(re.findall(r'<table', s)),
    '本节回顾': len(re.findall(r'<h[2-6]\b[^>]*>(?:<span>)?本节回顾(?:</span>)?</h[2-6]>', s)),
    '代码实测': len(re.findall(r'<span>代码实测', s)),
    '照实说': len(re.findall(r'<span>照实说</span>', s)),
    '回头串一遍': len(re.findall(r'回头串一遍', s)),
    '三档标注': len(re.findall(r'【(跑一遍即可|建议手敲|选做)】', s)),
    '字数(纯文本)': len(plain),
}

print('1.9 标题出现次数:', s.count('1.9 评估的统计基础'),
      '| 速查现编号:', s.count('1.10 本篇速查与逻辑链'),
      '| 残留 1.11 速查:', s.count('1.11 本篇速查与逻辑链'))
print('1.8 引用已修正:', s.count('把 1.6 的精确率、召回率搬到'), '处')
for k, v in stats.items():
    print('%-12s %s' % (k, v))
print()
if issues:
    print('!!! 发现 %d 个问题:' % len(issues))
    for x in issues[:20]:
        print('   -', x)
    sys.exit(1)
print('全部校验通过')
