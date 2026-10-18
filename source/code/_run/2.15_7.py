def median_ms(fn, *a, reps=31):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(*a); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000

te_e, ge, ce = exact_scan(x, g, h)
th_h, gh, ch = hist_scan(x, g, h)
print(f"样本数 n = {n:,}")
print(f"精确法：候选点 {ce:,} 个，最佳阈值 {te_e:.4f}，gain={ge:.4f}，中位耗时 {median_ms(exact_scan, x, g, h):.2f} ms")
print(f"直方图：候选点 {ch:,} 个（256 桶），最佳阈值 {th_h:.4f}，gain={gh:.4f}，中位耗时 {median_ms(hist_scan, x, g, h):.2f} ms")
for b in (16, 64, 256, 1024):
    _, gb, cb = hist_scan(x, g, h, b)
    print(f"  {b:>4} 桶：gain={gb:.5f}（精确 {ge:.5f}），候选点 {cb}")
