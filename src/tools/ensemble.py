"""Mean of two segmenters (same interface as UNetSegmenter, numpy only).

segment(img)       -> (mean proba > 0.5, mean proba)
segment_mc(img, T) -> (mask, mean_p, std_p): mean_p = average of the two MC means; std_p = standard deviation of the
                      equal mixture of the two predictive distributions (law of total variance):
                      sqrt((sA^2 + sB^2) / 2 + ((mA - mB) / 2)^2). It therefore also grows where the models disagree.
"""
import numpy as np


class MeanSegmenter:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def segment(self, img):
        p = (np.asarray(self.a.segment(img)[1], np.float32) + np.asarray(self.b.segment(img)[1], np.float32)) / 2
        return p > 0.5, p

    def segment_mc(self, img, T: int = 10):
        ra, rb = self.a.segment_mc(img, T), self.b.segment_mc(img, T)
        ma, mb = (np.asarray(r[1] if len(r) >= 3 and r[1] is not None else self._proba(s, img), np.float32)
                  for r, s in ((ra, self.a), (rb, self.b)))
        sa, sb = np.asarray(ra[-1], np.float32), np.asarray(rb[-1], np.float32)
        mean = (ma + mb) / 2
        std = np.sqrt((sa ** 2 + sb ** 2) / 2 + ((ma - mb) / 2) ** 2)
        return mean > 0.5, mean, std

    @staticmethod
    def _proba(seg, img):
        return seg.segment(img)[1]
