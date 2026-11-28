"""Local core-book browser regression using installed Edge; no external service."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import tempfile

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parent.parent


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def reading_layout(page):
    result = page.evaluate("""() => {
        const write = document.getElementById('write');
        const width = document.documentElement.clientWidth;
        const outside = [];
        for (const element of write.querySelectorAll('h1,h2,h3,h4,p,li,blockquote,figure,table,pre,details')) {
            if (!element.getClientRects().length) continue;
            let clipped = false;
            for (let parent = element.parentElement; parent && parent !== write; parent = parent.parentElement) {
                if (['auto', 'scroll', 'hidden'].includes(getComputedStyle(parent).overflowX)) { clipped = true; break; }
            }
            const rect = element.getBoundingClientRect();
            if (!clipped && (rect.left < -2 || rect.right > width + 2)) {
                outside.push({tag: element.tagName, text: element.textContent.trim().slice(0, 60)});
            }
        }
        return {viewport: width, pageWidth: document.documentElement.scrollWidth,
            fontSize: parseFloat(getComputedStyle(write).fontSize), sections: write.querySelectorAll('h2').length, tables: write.querySelectorAll('table').length,
            codeBlocks: write.querySelectorAll('pre').length,
            formulas: write.querySelectorAll('mjx-container').length, outside};
    }""")
    assert result['pageWidth'] <= result['viewport'], result
    assert not result['outside'], result
    assert result['sections'] == 117 and result['formulas'] == 55, result
    return result


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT)))
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    errors = []
    captures = Path(tempfile.gettempdir())
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
                headless=True,
            )
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.on("pageerror", lambda error: errors.append(str(error)))
                origin = f"http://127.0.0.1:{server.server_port}/"
                external = []
                page.on("request", lambda request: external.append(request.url)
                        if request.url.startswith(("http:", "https:")) and not request.url.startswith(origin) else None)
                page.route("**/*", lambda route: route.continue_()
                           if route.request.url.startswith((origin, "data:")) else route.abort())
                page.goto(origin + "index.html", wait_until="networkidle")
                page.locator("#ui-toc a").first.wait_for()
                page.evaluate("MathJax.startup.promise")
                assert page.evaluate("""() => {
                    const ids = Array.from(document.querySelectorAll('[id]'), el => el.id);
                    return ids.length === new Set(ids).size;
                }""")
                for section in ('d0-reading-terms', 'd45-loop-transformer', 'd104-glm-agent-rl', 'd117-zcode', 'd117-openai-harness', 'd116-eval-saturation', 'd113-tool-design',
                                'd45-qwen4-202611', 'd412-claude-202611', 'd117-claude-team-202611',
                                'd114-async-subagents-202611', 'd117-qwen-live-delivery', 'd114-dynamic-harness'):
                    assert page.locator('#write #' + section).count() == 1, section
                page.locator("#write a[href='#d45-qwen4-202611']").first.click()
                page.wait_for_function("Math.abs(document.getElementById('d45-qwen4-202611').getBoundingClientRect().top) < 150")
                assert 'Qwen4-Max' in page.locator('#d45-qwen4-202611').inner_text()
                assert page.evaluate("""async () => {
                    const img = document.querySelector('img[data-diagram="qwen-hybrid"]');
                    await img.decode();
                    window.scrollTo({top: window.scrollY + img.getBoundingClientRect().top - 70, behavior: 'instant'});
                    for (let i = 0; i < 5; i++) await new Promise(requestAnimationFrame);
                    return Math.abs(img.getBoundingClientRect().top - 70) < 5;
                }""")
                panel = page.locator('#write details').filter(has_text='Codespaces 仓库入口').first
                panel.locator('summary').click()
                local_link = panel.get_by_role('link', name='本地查看')
                assert page.request.get(local_link.get_attribute('href')).ok
                assert panel.get_by_role('link', name='GitHub 源码').get_attribute('href').endswith(panel.locator('code').inner_text())
                assert panel.get_by_role('link', name='Codespaces 仓库入口').get_attribute('href') == 'https://github.com/codespaces/new/Essential1220/presales-tech-guide'
                panel.locator('summary').click()
                assert page.locator("#write .md-math-block").count() == 55
                assert page.locator("#write mjx-container[jax='SVG']").count() == 55
                assert page.locator("mjx-container [data-mml-node='merror']").count() == 0
                assert page.locator("mjx-container [fill='red']").count() == 0
                layouts = [reading_layout(page)]
                page.locator('#ui-fs').click()
                assert page.locator('body').evaluate("el => el.classList.contains('ui-fs3')")
                layouts.append(reading_layout(page))
                assert layouts[-1]['fontSize'] > layouts[-2]['fontSize']
                page.locator('#ui-fs').click()
                page.locator('#ui-fs').click()
                page.locator('#ui-wrap').click()
                assert not page.locator('body').evaluate("el => el.classList.contains('code-wrap')")
                assert page.locator('#write pre').first.evaluate("el => getComputedStyle(el).whiteSpace === 'pre'")
                reading_layout(page)
                page.locator('#ui-wrap').click()
                assert page.locator('#write pre').first.evaluate("el => getComputedStyle(el).whiteSpace === 'pre-wrap'")
                page.locator("#write .md-math-block").first.scroll_into_view_if_needed()
                page.wait_for_function("document.getElementById('cp-name').textContent.includes('第四篇')", timeout=2500)
                page.wait_for_function("""() => {
                    const expected = Math.min(100, Math.round(window.scrollY /
                        Math.max(1, document.documentElement.scrollHeight - window.innerHeight) * 100));
                    return document.getElementById('cp-pct').textContent === expected + '%';
                }""", timeout=2500)
                page.screenshot(path=str(captures / "core-book-math-desktop.png"))
                assert page.locator("#write h1").count() == 12
                assert page.locator("#write h2").count() == 117
                assert page.locator("#ui-sprint").inner_text() == "概念速查"
                assert page.locator("#ui-toc a[data-target='第二十二篇agent动手篇']").count() == 1
                assert page.locator("#ui-toc a[data-target='第十一篇云计算篇']").count() == 0
                broken = page.locator("#write img").evaluate_all(
                    "nodes => nodes.filter(img => img.complete && img.naturalWidth === 0).map(img => img.src)"
                )
                assert not broken, broken
                figure = page.locator("#write figure svg").first
                figure.scroll_into_view_if_needed()
                figure.click()
                page.locator(".img-zoom.show").wait_for()
                page.keyboard.press("Escape")
                page.locator(".img-zoom.show").wait_for(state="hidden")
                page.locator("#ui-search").fill("幂等")
                assert page.locator("#ui-toc a:not(.ui-hide)").count() > 1
                page.locator("#ui-search").fill("不存在的主题xyz")
                assert page.locator("#ui-toc a:not(.ui-hide)").count() == 0
                page.locator("#ui-search").fill("")
                page.locator("#ui-sprint").click()
                page.wait_for_function("location.hash === '#d0-sprint'")
                page.wait_for_function("Math.abs(document.getElementById('d0-sprint').getBoundingClientRect().top) < 150")
                assert "关键概念" in page.locator("#write").inner_text()
                page.screenshot(path=str(captures / "core-book-desktop.png"))
                page.keyboard.press("Alt+s")
                assert page.evaluate("location.hash") == "#d0-sprint"
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_function("document.body.classList.contains('ui-narrow')")
                layouts.append(reading_layout(page))
                page.locator("#ui-menu").click()
                assert "ui-open" in page.locator("#ui-side").get_attribute("class")
                page.locator('#ui-fs').click()
                layouts.append(reading_layout(page))
                assert layouts[-1]['fontSize'] > layouts[-2]['fontSize']
                page.locator('#ui-fs').click()
                page.locator('#ui-fs').click()
                page.locator("#ui-search").fill("11.7")
                target = page.locator("#ui-toc a[data-target='227-harness权限沙箱恢复与长时运行']")
                target.click()
                assert "ui-open" not in page.locator("#ui-side").get_attribute("class")
                page.wait_for_function("location.hash.includes('227-harness')")
                page.wait_for_function("Math.abs(document.getElementById('227-harness权限沙箱恢复与长时运行').getBoundingClientRect().top) < 150")
                page.wait_for_function("document.getElementById('ui-side').getBoundingClientRect().right <= 1")
                page.screenshot(path=str(captures / "core-book-mobile.png"))
                page.locator("#write .md-math-block").first.scroll_into_view_if_needed()
                page.wait_for_function("document.getElementById('cp-name').textContent.includes('第四篇')", timeout=2500)
                page.wait_for_function("""() => {
                    const expected = Math.min(100, Math.round(window.scrollY /
                        Math.max(1, document.documentElement.scrollHeight - window.innerHeight) * 100));
                    return document.getElementById('cp-pct').textContent === expected + '%';
                }""", timeout=2500)
                assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
                page.screenshot(path=str(captures / "core-book-math-mobile.png"))
                diagrams = ('glm-loop', 'qwen-hybrid', 'async-harness', 'cnn-window', 'sampling-nucleus',
                            'graph-rag-path', 'training-routes', 'packing-boundaries', 'parallel-layout', 'parallel-tp', 'parallel-pp',
                            'grpo-group', 'mcp-sequence', 'checkpoint-idempotency')
                assert page.locator('#write [data-diagram]').count() == len(diagrams)
                assert page.locator('#write svg[data-diagram]').count() == 0
                assert page.locator('#write img[data-official]').count() == len(diagrams)
                for name in diagrams:
                    diagram = page.locator('#write [data-diagram="' + name + '"]')
                    assert diagram.count() == 1
                    diagram.scroll_into_view_if_needed()
                    official = diagram.get_attribute('data-official')
                    if official:
                        diagram.evaluate('img => img.decode()')
                    if official:
                        assert diagram.evaluate('img => img.complete && img.naturalWidth > 0')
                        assert diagram.evaluate('img => img.naturalWidth === Number(img.getAttribute("width")) && img.naturalHeight === Number(img.getAttribute("height"))')
                        assert diagram.evaluate('img => Math.abs(img.getBoundingClientRect().width / img.getBoundingClientRect().height - img.naturalWidth / img.naturalHeight) < 0.005')
                        assert diagram.get_attribute('alt')
                        assert diagram.locator('..').get_by_role('link').count() == 1
                    else:
                        outside = diagram.evaluate("""svg => Array.from(svg.querySelectorAll('text')).filter(el => {
                            const box = el.getBBox(), view = svg.viewBox.baseVal;
                            return box.x < 0 || box.y < 0 || box.x + box.width > view.width || box.y + box.height > view.height;
                        }).map(el => el.textContent)""")
                        assert not outside, (name, outside)
                    assert page.evaluate('document.documentElement.scrollWidth <= document.documentElement.clientWidth')
                    diagram.click()
                    viewer = page.locator('.img-zoom.show')
                    viewer.wait_for()
                    enlarged = viewer.locator('[data-diagram]')
                    assert enlarged.get_attribute('data-diagram') == name
                    assert enlarged.bounding_box()['width'] >= (1100 if official else 680)
                    if official:
                        assert enlarged.get_attribute('src') == diagram.get_attribute('src')
                        assert enlarged.evaluate('img => img.complete && img.naturalWidth > 0')
                        if name == 'qwen-hybrid':
                            assert viewer.locator('.img-zoom-inner').evaluate('el => { el.scrollTop = 120; return el.scrollTop > 0; }')
                    assert viewer.locator('.img-zoom-inner').evaluate('el => el.scrollWidth > el.clientWidth')
                    assert viewer.locator('.img-zoom-inner').evaluate('el => { el.scrollLeft = 160; return el.scrollLeft > 0; }')
                    page.keyboard.press('Escape')
                    viewer.wait_for(state='hidden')
                wide_index = page.locator('#write table').evaluate_all("nodes => nodes.findIndex(el => el.scrollWidth > el.clientWidth + 5)")
                if wide_index >= 0:
                    assert page.locator('#write table').nth(wide_index).evaluate('el => { el.scrollLeft = 100; return el.scrollLeft > 0; }')
                for width, height in ((1440, 1000), (390, 844)):
                    page.set_viewport_size({'width': width, 'height': height})
                    support = page.locator('#write .book-support')
                    support.scroll_into_view_if_needed()
                    assert '请我喝瓶可乐' in page.locator('#support-author').inner_text()
                    assert page.evaluate("document.getElementById('support-author').compareDocumentPosition(document.getElementById('d0-route-a')) & Node.DOCUMENT_POSITION_FOLLOWING")
                    assert page.locator('#write a[href="#support-author"]').count() >= 1
                    assert support.locator('img').count() == 2
                    for image in support.locator('img').all():
                        image.scroll_into_view_if_needed()
                        image.evaluate('img => img.decode()')
                        assert image.evaluate('img => img.naturalWidth === Number(img.getAttribute("width")) && img.naturalHeight === Number(img.getAttribute("height"))')
                        assert image.bounding_box()['width'] <= 241
                        image.click()
                        page.locator('.img-zoom.show img').wait_for()
                        assert page.locator('.img-zoom.show img').get_attribute('src') == image.get_attribute('src')
                        page.keyboard.press('Escape')
                        page.locator('.img-zoom.show').wait_for(state='hidden')
                    reading_layout(page)
                    support.scroll_into_view_if_needed()
                    page.screenshot(path=str(captures / ('book-support-desktop.png' if width == 1440 else 'book-support-mobile.png')))
                assert not errors, errors
                assert not external, external
                print(json.dumps({"h1": 12, "h2": 117, "rendered_formulas": 55,
                    "external_requests": external, "broken_images": broken, "reading_layouts": layouts,
                    "page_errors": errors, "desktop": str(captures / "core-book-desktop.png"),
                    "mobile": str(captures / "core-book-mobile.png"),
                    "checks": ["support_qr_images_and_zoom", "whole_book_layout", "font_size_controls", "code_wrap_controls", "wide_table_scroll", "core_scope", "official_image_sources_and_dimensions", "mobile_diagram_zoom_pan", "unique_anchors", "frontier_navigation", "local_code_link", "github_codespaces_links", "offline_math", "math_mobile_overflow", "reading_progress", "image_zoom", "search_hit", "search_empty", "concept_navigation",
                               "keyboard_shortcut", "mobile_drawer", "section_navigation"]},
                    ensure_ascii=False))
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


if __name__ == "__main__":
    main()
