# 1.10 的两个"改哪会坏"变体：差值从 2 个点缩到 1 个点；Lift 里把最高分箱的坏人率砍半
import math
def ztest(p1, p2, n1, n2):
    h1, h2 = p1*n1, p2*n2
    pool = (h1+h2)/(n1+n2)
    se = math.sqrt(pool*(1-pool)*(1/n1+1/n2))
    z = (p1-p2)/se
    p = 2*(1-0.5*(1+math.erf(abs(z)/math.sqrt(2))))
    return z, p
for p1, p2, n in ((0.82,0.80,1000),(0.81,0.80,1000),(0.81,0.80,10000),(0.82,0.80,10000)):
    z,pv=ztest(p1,p2,n,n)
    print("A=%.0f%% B=%.0f%% 各 %6d 条：z=%.2f p=%.4f → %s"%(p1*100,p2*100,n,z,pv,"显著" if pv<0.05 else "不显著"))
K=20; single=1-0.5*(1+math.erf(2.0/math.sqrt(2)))
print("单侧 2σ 概率=%.4f；20 个并列至少一个=%.2f；改成只比 2 个=%.2f"%(single,1-(1-single)**20,1-(1-single)**2))
brA=[0.14,0.08,0.05,0.03,0.02,0.015,0.01,0.007,0.005,0.003]
brA2=[0.07,0.08,0.05,0.03,0.02,0.015,0.01,0.007,0.005,0.003]
for tag,br in (("A 原样",brA),("A 最高分箱砍半",brA2)):
    base=sum(br)/len(br)
    cum,ks=0.0,0.0
    for i,r in enumerate(br):
        cum+=r/(base*len(br)); ks=max(ks,abs(cum-(i+1)/len(br)))
    print("%s：基准 %.1f%%｜Lift %.1f 倍｜前10%%抓到 %.1f%%｜KS %.2f"%(tag,base*100,br[0]/base,cum and br[0]/(base*len(br))*100,ks))
