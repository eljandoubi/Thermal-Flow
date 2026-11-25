| real pairs | training data | seeds | mAP@50 (range) | change vs real only | mAP@50:95 | recall | precision |
|---|---|---|---|---|---|---|---|
| 0 | visible images only (no thermal) | 2 | 0.428 (0.411 to 0.445) | - | 0.134 | 0.419 | 0.531 |
| 10 | real thermal only | 2 | 0.268 (0.244 to 0.291) | - | 0.077 | 0.327 | 0.529 |
| 10 | + grayscale of the visible images | 2 | 0.434 (0.412 to 0.455) | +0.166 | 0.135 | 0.491 | 0.540 |
| 10 | + CNN translation | 2 | 0.368 (0.326 to 0.409) | +0.100 | 0.112 | 0.406 | 0.543 |
| 10 | + Flow Matching translation | 2 | 0.325 (0.307 to 0.343) | +0.057 | 0.095 | 0.401 | 0.514 |
| 10 | + real thermal of the same scenes | 2 | 0.636 (0.622 to 0.651) | +0.369 | 0.231 | 0.643 | 0.617 |
| 100 | real thermal only | 2 | 0.501 (0.480 to 0.521) | - | 0.168 | 0.534 | 0.622 |
| 100 | + grayscale of the visible images | 2 | 0.544 (0.526 to 0.561) | +0.043 | 0.179 | 0.595 | 0.537 |
| 100 | + CNN translation | 2 | 0.530 (0.519 to 0.540) | +0.029 | 0.176 | 0.537 | 0.560 |
| 100 | + Flow Matching translation | 2 | 0.517 (0.501 to 0.532) | +0.016 | 0.167 | 0.547 | 0.554 |
| 100 | + real thermal of the same scenes | 2 | 0.664 (0.659 to 0.669) | +0.164 | 0.243 | 0.646 | 0.680 |
