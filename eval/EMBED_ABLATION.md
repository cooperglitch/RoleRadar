# Which text to embed? (dense and hybrid retrieval)

| Embedded text | Dense nDCG@10 | Dense P@10 | Hybrid nDCG@10 | Hybrid P@10 |
|---|---|---|---|---|
| A: title+dept+skills+450 chars | 0.651 (0.57-0.73) | 0.413 (0.34-0.48) | 0.781 (0.72-0.84) | 0.555 (0.49-0.63) |
| B: title+dept+skills | 0.641 (0.56-0.72) | 0.442 (0.37-0.52) | 0.799 (0.74-0.85) | 0.596 (0.52-0.67) |
| C: title only | 0.682 (0.61-0.75) | 0.474 (0.40-0.55) | 0.819 (0.76-0.87) | 0.597 (0.52-0.67) |
