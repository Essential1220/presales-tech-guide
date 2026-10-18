// 图内文字体检：在浏览器控制台或用 browser-use 的 evaluate_script 跑这段。
// 返回每张内联 SVG 的文字重叠对与出框项；全 0 才算这张图能看。
// 用法：改完任何 SVG 后，刷新页面再跑一次（手摆坐标很容易压字，肉眼容易漏）。
() => {
  const out = [];
  document.querySelectorAll('#write svg').forEach((sv, idx) => {
    const ts = [...sv.querySelectorAll('text')].map(t => {
      const b = t.getBoundingClientRect();
      return { x1: b.left, x2: b.right, y1: b.top, y2: b.bottom, s: t.textContent.slice(0, 16) };
    });
    const box = sv.getBoundingClientRect();
    const overlaps = [];
    for (let i = 0; i < ts.length; i++) {
      for (let j = i + 1; j < ts.length; j++) {
        const a = ts[i], b = ts[j];
        if (a.x1 < b.x2 && b.x1 < a.x2 && a.y1 < b.y2 && b.y1 < a.y2) overlaps.push(a.s + ' ∩ ' + b.s);
      }
    }
    const spill = ts.filter(t => t.x2 > box.right + 1 || t.x1 < box.left - 1).map(t => t.s);
    out.push({ svg: idx, texts: ts.length, overlaps, spill });
  });
  return JSON.stringify(out);
}
