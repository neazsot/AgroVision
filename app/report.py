from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

pdfmetrics.registerFont(TTFont("Golos", str(Path(__file__).parent / "fonts/g400.ttf")))
COLORS = [
    (193, 85, 49),
    (246, 177, 71),
    (236, 216, 104),
    (161, 202, 98),
    (57, 158, 92),
    (6, 93, 72),
]
LIMITS = [0.2, 0.4, 0.6, 0.7, 0.8]
LABELS = ["< 0,2", "0,2–0,4", "0,4–0,6", "0,6–0,7", "0,7–0,8", "≥ 0,8"]


def preview(scene, common):
    pixels = np.full((*common.shape, 3), [245, 247, 246], dtype=np.uint8)
    pixels[scene["inside"]] = [185, 195, 198]
    pixels[common] = np.array(COLORS)[np.digitize(scene["ndvi"][common], LIMITS)]
    return ImageOps.pad(
        Image.fromarray(pixels),
        (800, 520),
        Image.Resampling.NEAREST,
        color=(245, 247, 246),
    )


def report(scenes, common, means, center, requested):
    buf = BytesIO()
    c = Canvas(buf, pagesize=(842, 595))
    c.setTitle("AgroVision • Анализ поля")

    def text(x, y, s, size=13):
        c.setFont("Golos", size)
        c.drawString(x, y, s)

    c.setFillColorRGB(0.04, 0.25, 0.21)
    text(32, 548, "AgroVision    /    Анализ поля", 26)
    text(
        32,
        515,
        f"Центр поля   {center.y:.5f}, {center.x:.5f}     •     Sentinel-2 L2A     •     10 м     •     Даты UTC",
    )
    text(
        32,
        488,
        f"В расчёте {common.sum()/100:.2f} га из {scenes[0]['inside'].sum()/100:.2f} га по сетке 10 м",
    )
    if len(means) == 2:
        text(535, 488, f"Изменение среднего NDVI   {means[1]-means[0]:+.3f}")
    for j, item in enumerate(scenes):
        x = 32 + 400 * j if len(means) == 2 else 230
        text(x, 447, f"{item['date']}     •     Средний NDVI  {means[j]:.3f}", 17)
        c.drawImage(ImageReader(preview(item, common)), x, 191, 376, 244)
        text(x, 173, f"Запрос на {requested[j]}    /    {item['id']}", 10)
    for j, color in enumerate(COLORS):
        c.setFillColorRGB(*(x / 255 for x in color))
        c.rect(32 + 130 * j, 136, 129, 12, fill=1, stroke=0)
    c.setFillColorRGB(0.04, 0.25, 0.21)
    for j, label in enumerate(LABELS):
        text(32 + 130 * j, 117, label, 11)
    text(
        32,
        87,
        "Серый цвет — исключённые пиксели. Для сравнения используются только общие ясные участки.",
    )
    text(
        32,
        64,
        "Изменение NDVI может быть связано с фазой роста. Причину нужно проверить в поле.",
    )
    text(
        32,
        26,
        "Содержит изменённые данные Copernicus Sentinel    /    Earth Search    /    SCL 4 и 5",
        11,
    )
    c.save()
    return buf.getvalue()
