print(f"Top-{N} 精准率 = {sum(hits)}/{N} = {sum(hits)/N:.2f}")
print(f"Top-{N} 召回率 = {sum(hits)}/{len(liked)} = {sum(hits)/len(liked):.2f}")
