"""Print reproducible geometric descriptors without using any recording or gallery pixels."""

import json

import click
import cv2
import numpy as np

from pitchside_ads.football.plugins.graphic_hints import _signature


def shapes():
    for j in [0, 1]:
        im = np.full((80, 160, 3), [35, 35, 42], np.uint8)
        for k in range(3):
            x = 18 + k * 32
            top = 33 - 15 * k
            cv2.fillConvexPoly(
                im,
                np.int32(
                    [
                        [x, top + 9],
                        [x + 24, top],
                        [x + 24 + (50 - top) * 0.65, 50],
                        [x + (41 - top) * 0.65, 50],
                    ]
                ),
                (251, 251, 251),
            )
        if j == 0:
            cv2.rectangle(im, (7, 56), (152, 76), (230, 230, 230), -1)
        yield "adidas", cv2.GaussianBlur(im, (7, 7), 2)
    for x in [60, 75, 90]:
        for w in [24, 34]:
            im = np.full((80, 160, 3), [168, 67, 22], np.uint8)
            cv2.rectangle(im, (0, 0), (12, 80), (235, 210, 174), -1)
            cv2.rectangle(im, (145, 0), (160, 80), (235, 210, 174), -1)
            cv2.rectangle(im, (x + w, 0), (140, 80), (166, 30, 13), -1)
            for sign in [-1, 1]:
                cv2.ellipse(
                    im, (x + sign * w // 2, 70), (w // 2, 52), 0, 180, 360, (255, 197, 106), 10
                )
            yield "mcdonalds", cv2.GaussianBlur(im, (21, 21), 6)


if __name__ == "__main__":
    click.echo(
        json.dumps(
            [dict(brand_id=brand, code=_signature(image)) for brand, image in shapes()], indent=2
        )
    )
