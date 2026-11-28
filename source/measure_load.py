"""Measure local book load cost in installed Edge; loopback only, no external service."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import sys

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

OBSERVER = """
window.__longTasks = [];
new PerformanceObserver(list => {
  for (const e of list.getEntries()) window.__longTasks.push([Math.round(e.startTime), Math.round(e.duration)]);
}).observe({type: 'longtask', buffered: true});
window.__cls = 0;
new PerformanceObserver(list => {
  for (const e of list.getEntries()) if (!e.hadRecentInput) window.__cls += e.value;
}).observe({type: 'layout-shift', buffered: true});
window.__lcp = 0;
new PerformanceObserver(list => {
  const all = list.getEntries(); window.__lcp = all[all.length - 1].startTime;
}).observe({type: 'largest-contentful-paint', buffered: true});
"""


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run(page_name, viewport, cpu_rate):
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(ROOT)))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=EDGE, headless=True)
            try:
                page = browser.new_page(viewport=viewport)
                cdp = page.context.new_cdp_session(page)
                cdp.send("Performance.enable")
                if cpu_rate > 1:
                    cdp.send("Emulation.setCPUThrottlingRate", {"rate": cpu_rate})
                page.add_init_script(OBSERVER)
                page.goto(f"http://127.0.0.1:{server.server_port}/{page_name}", wait_until="load")
                page.wait_for_timeout(300)
                math_ms = page.evaluate("""async () => {
                  if (!window.MathJax || !MathJax.startup) return null;
                  const t = performance.now(); await MathJax.startup.promise; return Math.round(performance.now() - t);
                }""")
                page.wait_for_timeout(1500)
                nav = page.evaluate("""() => {
                  const n = performance.getEntriesByType('navigation')[0];
                  const fcp = performance.getEntriesByName('first-contentful-paint')[0];
                  return {domInteractive: Math.round(n.domInteractive), dcl: Math.round(n.domContentLoadedEventEnd),
                          load: Math.round(n.loadEventEnd), fcp: fcp ? Math.round(fcp.startTime) : null,
                          lcp: Math.round(window.__lcp), cls: +window.__cls.toFixed(4),
                          longTasks: window.__longTasks, nodes: document.getElementsByTagName('*').length,
                          transfer: n.transferSize, mathContainers: document.querySelectorAll('mjx-container').length};
                }""")
                nav["mathAfterLoadMs"] = math_ms
                nav["longTaskTotalMs"] = sum(d for _, d in nav["longTasks"])
                nav["maxLongTaskMs"] = max([d for _, d in nav["longTasks"]] or [0])
                metrics = {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
                nav["scriptDurationS"] = round(metrics.get("ScriptDuration", 0), 3)
                nav["layoutDurationS"] = round(metrics.get("LayoutDuration", 0), 3)
                nav["recalcStyleDurationS"] = round(metrics.get("RecalcStyleDuration", 0), 3)
                nav["jsHeapMB"] = round(metrics.get("JSHeapUsedSize", 0) / 2**20, 1)
                # interaction latency: open search and type
                nav["searchFillMs"] = None
                if page.locator("#ui-search").count():
                    start = page.evaluate("performance.now()")
                    page.locator("#ui-search").fill("幂等")
                    nav["searchFillMs"] = round(page.evaluate("performance.now()") - start)
                del nav["longTasks"]
                return nav
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()


def main():
    page_name = sys.argv[1] if len(sys.argv) > 1 else "index.html"
    report = {
        "desktop": run(page_name, {"width": 1440, "height": 1000}, 1),
        "mobile_cpu4x": run(page_name, {"width": 390, "height": 844}, 4),
        "bytes": (ROOT / page_name).stat().st_size,
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
