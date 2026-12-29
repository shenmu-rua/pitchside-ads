"""Read uncertain pitchside logos without adding observations to the exposure clock."""

import re
from collections import Counter
from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES


def _key(text):
    return "".join(c for c in text.lower().replace("+", "plus") if c.isalnum())


class _Reader:
    def __init__(self, path, sha256):
        import hashlib

        import onnxruntime as ort

        from pitchside_ads.football.brand_gallery import local_file, local_path

        data = local_file(local_path(str(path))).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ConfigError("OCR 权重摘要不匹配")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        chars = self.session.get_modelmeta().custom_metadata_map.get("character", "")
        self.keys = ["", *chars.splitlines(), " "]
        if not chars or self.session.get_outputs()[0].shape[-1] != len(self.keys):
            raise ConfigError("OCR 字典与输出不匹配")
        self.name = self.session.get_inputs()[0].name

    def __call__(self, image):
        import cv2

        h, w = image.shape[:2]
        width = max(16, min(640, round(w * 48 / h)))
        pixels = cv2.resize(image, (width, 48)).astype("float32") / 127.5 - 1
        probs = self.session.run(None, {self.name: pixels.transpose(2, 0, 1)[None]})[0][0]
        ids = probs.argmax(1)
        indices = [i for i, k in enumerate(ids) if k and (not i or k != ids[i - 1])]
        if not indices:
            return "", 0.0
        return "".join(self.keys[ids[i]] for i in indices), float(probs[indices].max(1).mean())


@STAGES.register(
    "adaptive-ocr",
    description="仅对拒识框按需追加邻帧文字证据",
    requires=("numpy", "cv2", "onnxruntime"),
    extra="onnx",
)
class AdaptiveOCR:
    def __init__(
        self,
        *,
        sha256: str,
        offsets: list[int],
        min_exact: float,
        min_repeat: float,
        min_visual: float,
        min_correlation: float,
        max_ms: int,
        max_candidates: int,
    ):
        if not (
            isinstance(sha256, str)
            and re.fullmatch("[0-9a-f]{64}", sha256)
            and isinstance(offsets, list)
            and 1 <= len(offsets) <= 6
            and all(type(n) is int and 1 <= n <= 24 for n in offsets)
            and offsets == sorted(set(offsets))
            and all(
                type(n) in (int, float) and 0 < n <= 1
                for n in (min_exact, min_repeat, min_visual, min_correlation)
            )
            and min_repeat <= min_exact
            and type(max_ms) is int
            and 0 < max_ms <= 1000
            and type(max_candidates) is int
            and 0 < max_candidates <= 4096
        ):
            raise ConfigError("自适应文字复核配置无效")
        self.sha256 = sha256
        self.offsets = offsets
        self.exact = min_exact
        self.repeat = min_repeat
        self.visual = min_visual
        self.correlation = min_correlation
        self.max_ms = max_ms
        self.limit = max_candidates

    def _read(self, reader, image, q, brand):
        import cv2
        import numpy as np

        from pitchside_ads.football.plugins.board_logos import _rectify

        patch = np.asarray(_rectify(image, q))
        for crop in (patch, cv2.copyMakeBorder(patch, 2, 2, 4, 4, cv2.BORDER_REPLICATE)):
            text, score = reader(crop)
            word = _key(text)
            if word == brand and score >= self.exact:
                return word, score
            if (
                len(brand) >= 6
                and len(word) == len(brand)
                and score >= self.repeat
                and sum(a != b for a, b in zip(brand, word, strict=True)) <= 1
            ):
                return word, score
        return None

    def _review(self, reader, images, frame, logo, brand, stats, check):
        import cv2
        import numpy as np

        key = _key(brand)
        index = frame["frame_index"]
        origin, ms = images[index]
        q = np.float32(logo["quad"]).reshape(4, 2)
        x, y, w, h = cv2.boundingRect(q)
        if x < 0 or y < 0 or x + w > origin.shape[1] or y + h > origin.shape[0] or min(w, h) < 2:
            return
        template = origin[y : y + h, x : x + w]
        if template.std(axis=(0, 1)).max() < 1:
            return
        left, top = max(0, x - 2 * w), max(0, y - h)
        votes = {}
        for delta in [0] + [sign * n for n in self.offsets for sign in (-1, 1)]:
            check()
            if index + delta not in images:
                continue
            image, t = images[index + delta]
            if image.shape != origin.shape:
                continue
            corr = 1.0
            points = q
            if delta:
                if (t - ms) * delta <= 0 or abs(t - ms) > self.max_ms:
                    continue
                area = image[top : y + 2 * h, left : x + 3 * w]
                _, corr, _, (u, v) = cv2.minMaxLoc(
                    cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                )
                if corr < self.correlation:
                    continue
                points = q + np.float32([u + left - x, v + top - y])
            if "masked_scoreboard" in frame:
                x0, y0, x1, y1 = frame["masked_scoreboard"]
                if (
                    points[:, 0].max() > x0
                    and points[:, 0].min() < x1
                    and points[:, 1].max() > y0
                    and points[:, 1].min() < y1
                ):
                    continue
            stats["reads"] += 1
            if delta:
                stats["additional"] += 1
            result = self._read(reader, image, points, key)
            if not result:
                continue
            word, score = result
            vote = dict(
                frame_index=index + delta, source_ms=t, score=score, correlation=min(1.0, corr)
            )
            group = votes.setdefault(word, [])
            group.append(vote)
            direct = word == key and score >= self.exact
            if (direct and not delta) or len(group) >= 2:
                logo["match"]["ocr"] = dict(brand_id=brand, word=word, evidence=group)
                stats["hints"] += 1
                return

    def __call__(self, frames, brands, *, video: Path, weights: Path, check):
        import cv2

        from pitchside_ads.football.brand_gallery import local_file

        reader = _Reader(weights, self.sha256)
        cap = cv2.VideoCapture(str(local_file(video)))
        stats = Counter(candidates=0, reads=0, additional=0, hints=0, skipped=0)
        try:
            if not cap.isOpened():
                raise ConfigError("OCR 无法读取原录像")
            for frame in frames:
                check()
                pending = []
                for logo in frame["logos"]:
                    m = logo.get("match") or {}
                    brand = brands.get(logo["id"])
                    if (
                        not brand
                        or len(_key(brand)) < 4
                        or m.get("withheld") not in ("low_score", "low_margin")
                        or m.get("temporal")
                        or m["score"] < self.visual
                        or (m["margin"] or 0) <= 0
                    ):
                        continue
                    if stats["candidates"] >= self.limit:
                        stats["skipped"] += 1
                        continue
                    stats["candidates"] += 1
                    pending.append((logo, brand))
                if not pending:
                    continue
                index = frame["frame_index"]
                start = max(0, index - max(self.offsets))
                images = {}
                if cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                    for j in range(start, index + max(self.offsets) + 1):
                        if not cap.grab():
                            break
                        if j != index and abs(j - index) not in self.offsets:
                            continue
                        ok, image = cap.retrieve()
                        if ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES)) == j + 1:
                            images[j] = (image, round(cap.get(cv2.CAP_PROP_POS_MSEC)))
                if index not in images or abs(images[index][1] - frame["source_ms"]) > 1:
                    stats["skipped"] += len(pending)
                    continue
                for logo, brand in pending:
                    self._review(reader, images, frame, logo, brand, stats, check)
        finally:
            cap.release()
        return dict(stats)

    def exact_text(self, frames, *, video: Path, weights: Path, brand_ids):
        """Read each eligible primary crop independently, without DINO ranking."""
        import cv2
        import numpy as np

        from pitchside_ads.football.brand_gallery import local_file
        from pitchside_ads.football.plugins.board_logos import _rectify

        keys = {}
        for brand in sorted(set(brand_ids)):
            word = _key(brand)
            if len(word) >= 4:
                keys[word] = brand if word not in keys else None
        reader = _Reader(weights, self.sha256)
        cap = cv2.VideoCapture(str(local_file(video)))
        index = -1
        hits = []
        tested = 0
        try:
            for frame in frames:
                while index < frame["frame_index"]:
                    if not cap.grab():
                        raise ConfigError("原录像解码不完整")
                    index += 1
                if not frame["logos"]:
                    continue
                ok, image = cap.retrieve()
                if (
                    not ok
                    or image.shape[:2] != (frame["height"], frame["width"])
                    or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - frame["source_ms"]) > 1
                ):
                    raise ConfigError("原录像与证据帧时间或尺寸不符")
                if "masked_scoreboard" in frame:
                    x, y, right, bottom = frame["masked_scoreboard"]
                    image[y:bottom, x:right] = 128
                for logo in frame["logos"]:
                    if not logo.get("match"):
                        continue
                    tested += 1
                    patch = np.asarray(_rectify(image, np.float32(logo["quad"]).reshape(4, 2)))
                    for crop in (
                        patch,
                        cv2.copyMakeBorder(patch, 2, 2, 4, 4, cv2.BORDER_REPLICATE),
                    ):
                        text, score = reader(crop)
                        brand = keys.get(_key(text))
                        if brand and score >= self.exact:
                            hits.append(
                                dict(
                                    id=logo["id"],
                                    source_ms=frame["source_ms"],
                                    brand_id=brand,
                                    score=score,
                                    word=_key(text),
                                )
                            )
                            break
        finally:
            cap.release()
        return {"tested": tested, "hints": hits}
