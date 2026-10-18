
(function () {
  function uiInit() {
  var doc = document, body = doc.body;
  var side = doc.createElement('div'); side.id = 'ui-side';
  side.innerHTML = '<div class="ui-head"><div class="ui-title">AI 技术与原理宝典</div>' +
    '<input id="ui-search" type="search" placeholder="搜目录：标题 / 关键词"></div>' +
    '<nav id="ui-toc"></nav>' +
    '<div id="ui-tools"><button id="ui-fs">字号 中</button>' +
    '<button id="ui-top">回顶</button></div>';
  body.appendChild(side);

  var menu = doc.createElement('button'); menu.id = 'ui-menu'; menu.textContent = '\u2630';
  menu.title = '目录'; body.appendChild(menu);

  // 目录树：h1 = 篇，h2 = 节
  var toc = doc.getElementById('ui-toc'), frag = doc.createDocumentFragment();
  var heads = [];
  Array.prototype.forEach.call(doc.querySelectorAll('#write h1, #write h2'), function (h) {
    if (!h.id) { h.id = 'uiauto-' + heads.length; }
    var a = doc.createElement('a');
    a.href = '#' + h.id;
    a.className = h.tagName === 'H1' ? 'ui-h1' : 'ui-h2';
    // 标题尾巴上的"进阶 / 核心必读"这类徽标文字不进目录，否则一行读不完
    a.textContent = h.textContent.trim().replace(/\s*(进阶|核心必读|必读|选读|入门)\s*$/, '');
    a.dataset.target = h.id;
    frag.appendChild(a); heads.push({ h: h, a: a });
  });
  toc.appendChild(frag);
  // 正文顶部那份 200 行的老"目录"和侧栏重复了，收起来（内容没删，侧栏就是它）
  var oldToc = doc.getElementById('目录');
  if (oldToc && oldToc.nextElementSibling && oldToc.nextElementSibling.tagName === 'UL') {
    oldToc.style.display = 'none';
    oldToc.nextElementSibling.style.display = 'none';
  }

  // 窄屏 / 抽屉
  function fit() {
    var narrow = window.innerWidth < 1080;
    body.classList.toggle('ui-narrow', narrow);
    body.classList.toggle('ui-shift', !narrow);
    if (!narrow) side.classList.remove('ui-open');
  }
  window.addEventListener('resize', fit); fit();
  menu.addEventListener('click', function () { side.classList.toggle('ui-open'); });
  toc.addEventListener('click', function (e) {
    if (e.target.tagName === 'A' && body.classList.contains('ui-narrow')) side.classList.remove('ui-open');
  });

  // 搜索过滤
  doc.getElementById('ui-search').addEventListener('input', function (e) {
    var q = e.target.value.trim().toLowerCase();
    heads.forEach(function (it) {
      var hit = !q || it.a.textContent.toLowerCase().indexOf(q) >= 0;
      it.a.classList.toggle('ui-hide', !hit);
    });
  });

  // 当前节高亮：滚动时找最后一个已经越过头部的标题
  var cur = null;
  function mark() {
    var best = null, y = window.scrollY + 90;
    heads.forEach(function (it) {
      var top = it.h.getBoundingClientRect().top + window.scrollY;
      if (top <= y) best = it;
    });
    if (best && best !== cur) {
      if (cur) cur.a.classList.remove('ui-on');
      best.a.classList.add('ui-on'); cur = best;
      var box = toc.getBoundingClientRect(), it = best.a.getBoundingClientRect();
      if (it.top < box.top || it.bottom > box.bottom) best.a.scrollIntoView({ block: 'center' });
    }
  }
  var tick = false;
  window.addEventListener('scroll', function () {
    if (!tick) { tick = true; requestAnimationFrame(function () { mark(); tick = false; }); }
  }); mark();

  // 字号三档 + 深浅色，记住选择
  var fsNames = ['小', '中', '大'], fs = parseInt(localStorage.getItem('ui-fs') || '1', 10);
  var fsBtn = doc.getElementById('ui-fs');
  function applyFs() {
    body.classList.remove('ui-fs1', 'ui-fs2', 'ui-fs3');
    body.classList.add('ui-fs' + (fs + 1));
    fsBtn.textContent = '字号 ' + fsNames[fs];
  }
  fsBtn.addEventListener('click', function () {
    fs = (fs + 1) % 3; localStorage.setItem('ui-fs', fs); applyFs();
  }); applyFs();

  // 只保留白色阅读：清掉历史遗留的深色状态，避免一打开就是黑底
  try {
    localStorage.removeItem('ui-dark');
    body.classList.remove('ui-dark');
  } catch (e) { }

  doc.getElementById('ui-top').addEventListener('click', function () {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  // 锚点跳转时，标题不被顶部进度条盖住
  doc.documentElement.style.scrollPaddingTop = '60px';
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', uiInit);
  else uiInit();
})();
