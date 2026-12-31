"""Match curated, tightly cropped commercial marks on rectified board strips."""

import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError


def gallery_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _references(path, digest):
    data = path.read_bytes()
    if len(data) > 1_000_000 or hashlib.sha256(data).hexdigest() != digest:
        raise ConfigError("标志图库清单已变化")
    items = json.loads(data)["items"]
    if not isinstance(items, list) or not 1 <= len(items) <= 128:
        raise ConfigError("标志图库须有 1 至 128 个样本")
    for item in items:
        name = item["brand"]
        filename = item["filename"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name != name.strip()
            or len(name) > 100
            or not name.isprintable()
            or re.search(r"fifa|world[ _-]*cup|sochi|世界杯", name, re.I)
            or not re.fullmatch(r"[\w.-]+\.png", filename)
        ):
            raise ConfigError("仅允许商业标志和品牌名样本")
        file = (path.parent / filename).resolve()
        if file.parent != path.parent or file.stat().st_size > 1_000_000:
            raise ConfigError("标志样本路径或大小无效")
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ConfigError("标志样本校验失败")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "PNG" or not 8 <= im.height <= 256 or not 8 <= im.width <= 1024:
                raise ConfigError("标志样本尺寸或格式无效")
            yield name, im.convert("RGB")


def _strip(pixels, mask):
    import cv2
    import numpy as np

    h, w = mask.shape
    lo = mask.argmax(0)
    hi = h - mask[::-1].argmax(0)
    valid = (hi - lo >= 7) & mask.any(0)
    if valid.sum() < 20:
        return None
    xx = np.arange(w)

    def smooth(z):
        return cv2.GaussianBlur(
            np.interp(xx, xx[valid], z[valid]).astype("f")[None, :], (31, 1), 6
        )[0]

    top = smooth(lo)
    heights = np.maximum(7, smooth(hi) - top)
    pos = np.cumsum(24 / heights)
    width = min(16384, int(pos[-1]))
    if width < 20:
        return None
    x = np.interp(np.arange(width), pos, xx).astype("f")
    y = (
        np.interp(x, xx, top)[None, :]
        + np.arange(-3, 27)[:, None] * np.interp(x, xx, heights)[None, :] / 24
    )
    strip = cv2.remap(pixels, np.tile(x, (30, 1)), y.astype("f"), cv2.INTER_LINEAR)
    strip[:, ~valid[x.astype(int)]] = 0
    return strip, x, y


def _descriptor(rgb):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    return gray - cv2.GaussianBlur(gray, (11, 1), 2.4), cv2.blur(
        rgb.astype("f") - gray[:, :, None], (5, 5)
    )


def repeated_score(patch, anchor):
    """Cross-check rectified patches using the compound-mark and strong color/edge gates."""
    import cv2
    import numpy as np

    size = (round(anchor.width * 22 / anchor.height), 22)
    if not 18 <= size[0] <= 440:
        return None
    a, b = (cv2.resize(np.asarray(p), size, interpolation=cv2.INTER_AREA) for p in (patch, anchor))
    if min(p.std((0, 1)).mean() for p in (a, b)) < 10:
        return None
    u, c = _descriptor(a)
    edge, chroma = _descriptor(b)
    corr = float((u * edge).sum() / max(1, np.linalg.norm(u) * np.linalg.norm(edge)))
    if corr < 0.51 or np.sqrt(np.mean((c - chroma) ** 2)) > 18:
        return None
    gray = [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in (a, b)]
    score = float(cv2.matchTemplate(*gray, cv2.TM_CCOEFF_NORMED)[0, 0])
    return score if score >= 0.82 else None


class MarkSearch:
    """Per-job immutable template bank. Only current-frame pixels can propose a box."""

    def __init__(self, path: Path, digest: str):
        import cv2
        import numpy as np

        self.bank = []
        try:
            for name, img in _references(path.resolve(), digest):
                pixels = np.asarray(img)
                if pixels.std((0, 1)).mean() < 8:
                    raise ConfigError("不能使用空白标志")
                widths = {
                    round(img.width * scale * 11 / img.height)
                    for scale in (0.45, 0.53, 0.61, 0.69, 0.77, 0.85, 0.93, 1, 1.08, 1.17, 1.27)
                }
                for w in sorted(widths):
                    if not 9 <= w <= 220:
                        continue
                    rgb = cv2.resize(pixels, (w * 2, 22), interpolation=cv2.INTER_AREA)
                    thumb = cv2.resize(rgb, (w * 2, 11), interpolation=cv2.INTER_AREA)
                    self.bank.append(
                        (name, w, cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY), *_descriptor(rgb))
                    )
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ConfigError("无法读取商业标志图库") from exc
        if not self.bank:
            raise ConfigError("缺少可用标志")

    def search(self, pixels, mask, support=frozenset(), *, reject_conflicts=False):
        import cv2
        import numpy as np

        norm = _strip(pixels, mask)
        if norm is None:
            return []
        strip, x, y = norm
        # Preserve both horizontal pixel phases on distant narrow lettering.
        small = cv2.resize(strip, (len(x), 15), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        if gray.std() < 12:
            return []
        hits = []
        for name, w, template, edge, chroma in self.bank:
            if 2 * w > gray.shape[1]:
                continue
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            best = scores.max(0)
            floor = 0.76 if w < 30 else 0.63
            if best.max() < floor:
                continue
            peaks = np.where(
                (best >= floor)
                & (best == cv2.dilate(best[None, :], np.ones((1, 2 * w), np.uint8))[0])
            )[0]
            for j in peaks[np.argsort(-best[peaks])[:20]]:
                left = int(j)
                r = left + 2 * w - 1
                h = 2 * int(scores[:, j].argmax())
                piece = strip[h : h + 22, left : r + 1]
                u, c = _descriptor(piece)
                corr = float((u * edge).sum() / max(1, np.linalg.norm(u) * np.linalg.norm(edge)))
                delta = float(np.sqrt(np.mean((c - chroma) ** 2)))
                if corr < 0.43 or delta > 20 or piece.std((0, 1)).mean() < 10:
                    continue
                q = tuple(
                    v
                    for row, col in ((h, left), (h, r), (h + 21, r), (h + 21, left))
                    for v in (round(float(x[col])), round(float(y[row, col])))
                )
                if (
                    q[2] - q[0] < 12
                    or min(q[5] - q[3], q[7] - q[1]) < 7
                    or min(q) < 0
                    or max(q[1::2]) >= mask.shape[0]
                ):
                    continue
                strong = best[j] >= max(0.73, floor) and corr >= 0.51 and delta <= 18
                hits.append((float(best[j]), name, q, bool(strong)))
        supported = set(support) | {n for _, n, _, strong in hits if strong}
        kept = []
        for score, name, q, strong in sorted(hits, reverse=True):
            if not strong and name not in supported:
                continue
            if any(
                min(q[2], p[2]) - max(q[0], p[0]) > 0.28 * min(q[2] - q[0], p[2] - p[0])
                for _, _, p, _ in kept
            ):
                continue
            kept.append((score, name, q, strong))
        if reject_conflicts:
            # Compare winners with all strong alternatives, including suppressed ties.
            return [
                hit
                for hit in kept
                if not any(
                    strong
                    and other != hit[1]
                    and min(hit[2][2], q[2]) - max(hit[2][0], q[0])
                    > 0.28 * min(hit[2][2] - hit[2][0], q[2] - q[0])
                    for _, other, q, strong in hits
                )
            ]
        return kept
