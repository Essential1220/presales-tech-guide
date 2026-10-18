W_SPAM = [1.9 if w in VOCAB[:12] else (0.45 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
W_HAM  = [0.45 if w in VOCAB[:12] else (1.9 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
chosen = [rng.choices(range(len(VOCAB)), weights=probs)[0] for _ in range(14)]
