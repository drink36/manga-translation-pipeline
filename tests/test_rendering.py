from pathlib import Path
import copy
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from manga_pipeline.rendering import _morph, _reflow, _wrap, export_cbz, render_page


def make_page(tmp_path, background="white"):
    image = Image.new("RGB", (240, 140), background)
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 50, 65, 65), fill="black")
    draw.rectangle((75, 50, 90, 65), fill="black")
    source = tmp_path / "source.png"
    image.save(source)
    return {"page_id": "page001", "source_path": str(source), "width": 240,
            "height": 140, "regions": [{"region_id": "r1", "bbox": [45, 45, 96, 71],
             "bubble_bbox": [15, 15, 225, 125], "kind": "text", "original_text": "AB",
             "uncertainty": [], "status": "auto_passed",
             "translation": {"text": "Hello", "status": "auto_passed", "issues": []}}]}


def config(**overrides):
    return {"font_size_min": 10, "font_size_max": 20, "padding": 5,
            "mask_dilation": 1, "inpaint": {"backend": "auto"}, **overrides}


def image_array(path):
    with Image.open(path) as image:
        return np.array(image)


def test_plain_fill_preserves_source_and_only_changes_erasure_or_type_area(tmp_path):
    page = make_page(tmp_path)
    before = Path(page["source_path"]).read_bytes()
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed", report
    assert report["regions"][0]["mask_source"] == "white_background_threshold"
    assert report["regions"][0]["overflow_pixels"] == 0
    assert Path(page["source_path"]).read_bytes() == before
    rendered = image_array(report["output_path"])
    original = image_array(page["source_path"])
    # The solid glyph block is gone. New text is drawn on the same spot, so it is not blank.
    assert np.all(original[50:66, 50:66] == 0)
    assert (rendered[50:66, 50:66] < 128).mean() < 0.5
    assert np.array_equal(rendered[:10], original[:10])
    assert np.array_equal(image_array(report["original_path"]), original)


def test_uncertain_and_missing_translation_retain_original(tmp_path):
    page = make_page(tmp_path)
    page["regions"][0]["uncertainty"] = ["OCR disagreement"]
    report = render_page(page, tmp_path / "uncertain", config())
    assert report["issues"][0]["code"] == "uncertain_text"
    assert np.array_equal(image_array(report["output_path"]), image_array(page["source_path"]))
    page["regions"][0]["translation"]["text"] = ""
    report = render_page(page, tmp_path / "missing", config())
    assert report["issues"][0]["code"] == "missing_translation"


def test_overflow_does_not_erase_original(tmp_path):
    page = make_page(tmp_path)
    page["regions"][0]["bubble_bbox"] = [45, 45, 60, 60]
    page["regions"][0]["translation"]["text"] = "A very long translation that cannot fit"
    report = render_page(page, tmp_path / "out", config(font_size_min=20))
    assert report["issues"][0]["code"] == "text_overflow"
    assert np.array_equal(image_array(report["output_path"]), image_array(page["source_path"]))


def test_artwork_never_receives_plain_fill_without_white_background(tmp_path):
    page = make_page(tmp_path, background=(150, 130, 100))
    mask = Image.new("L", (240, 140))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((50, 50, 65, 65), fill=255)
    draw.rectangle((75, 50, 90, 65), fill=255)
    mask_path = tmp_path / "glyph.png"
    mask.save(mask_path)
    page["regions"][0]["mask_path"] = str(mask_path)
    report = render_page(page, tmp_path / "out", config())
    assert report["issues"][0]["code"] == "inpaint_unavailable"
    assert np.array_equal(image_array(report["output_path"]), image_array(page["source_path"]))


def test_sfx_preservation_is_intentional_not_failure(tmp_path):
    page = make_page(tmp_path)
    page["regions"][0]["kind"] = "sfx"
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed"
    assert report["regions"][0]["status"] == "preserved"
    assert np.array_equal(image_array(report["output_path"]), image_array(page["source_path"]))


def test_overlap_is_reported_and_first_render_preserved(tmp_path):
    page = make_page(tmp_path)
    first = render_page(page, tmp_path / "first", config())
    duplicate = copy.deepcopy(page["regions"][0])
    duplicate["region_id"] = "r2"
    page["regions"].append(duplicate)
    report = render_page(page, tmp_path / "two", config())
    assert report["regions"][1]["status"] == "duplicate" and not report["issues"]
    assert np.array_equal(image_array(first["output_path"]), image_array(report["output_path"]))
    page["regions"][1].update(region_id="r3", bbox=[80, 45, 140, 71], original_text="Something else")
    report = render_page(page, tmp_path / "three", config())
    assert report["issues"][0]["code"] == "region_overlap"
    assert np.array_equal(image_array(first["output_path"]), image_array(report["output_path"]))


def test_preferred_source_wins_overlap(tmp_path):
    page = make_page(tmp_path)
    twin = copy.deepcopy(page["regions"][0])
    twin.update(region_id="r2", detected_by="qwen", translation={"text": "Hi", "status": "auto_passed", "issues": []})
    page["regions"].append(twin)
    statuses = lambda report: {r["region_id"]: r["status"] for r in report["regions"]}
    assert statuses(render_page(page, tmp_path / "order", config())) == {"r1": "auto_passed", "r2": "duplicate"}
    assert statuses(render_page(page, tmp_path / "qwen", config(prefer_on_overlap="qwen"))) == {"r1": "duplicate", "r2": "auto_passed"}


def test_dilation_past_bubble_edge_is_clipped_not_rejected(tmp_path):
    page = make_page(tmp_path)
    bubble = Image.new("L", (240, 140))
    ImageDraw.Draw(bubble).rectangle((15, 15, 225, 125), fill=255)
    ImageDraw.Draw(bubble).line((49, 15, 49, 125), fill=0)  # bubble edge touching the glyphs
    bubble.save(tmp_path / "bubble.png")
    page["regions"][0]["bubble_mask_path"] = str(tmp_path / "bubble.png")
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed", report
    changed = np.any(image_array(report["output_path"]) != image_array(page["source_path"]), axis=2)
    assert changed[50:66, 50:66].any() and not changed[:, 49].any()


def test_bubble_mask_constrains_text_not_only_bounding_box(tmp_path):
    page = make_page(tmp_path)
    bubble = Image.new("L", (240, 140))
    ImageDraw.Draw(bubble).ellipse((15, 15, 225, 125), fill=255)
    bubble_path = tmp_path / "bubble.png"
    bubble.save(bubble_path)
    page["regions"][0]["bubble_mask_path"] = str(bubble_path)
    page["regions"][0]["translation"]["text"] = "A short line inside a curved bubble"
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed", report
    changed = np.any(image_array(report["output_path"]) != image_array(page["source_path"]), axis=2)
    assert not np.any(changed & (np.array(bubble) == 0))


def test_text_is_placed_where_the_original_lettering_was(tmp_path):
    # Seen on a real chapter: text was centred on the bubble's bounding box, which a tail or
    # a second lobe pulls away from the lettering. 123 of 461 regions sat over 20 px too low.
    page = make_page(tmp_path)  # lettering centred at (70, 58), bubble box centred at (120, 70)
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed", report
    left, top, right, bottom = report["regions"][0]["text_bbox"]
    assert abs((left + right) / 2 - 70.5) <= 5 and abs((top + bottom) / 2 - 58) <= 5
    assert report["regions"][0]["placement"] == "lettering"


def test_text_falls_back_to_the_bubble_centre_when_the_lettering_spot_is_too_tight(tmp_path):
    page = make_page(tmp_path)
    bubble = Image.new("L", (240, 140))
    ImageDraw.Draw(bubble).ellipse((15, 15, 225, 125), fill=255)
    bubble_path = tmp_path / "bubble.png"
    bubble.save(bubble_path)
    page["regions"][0]["bubble_mask_path"] = str(bubble_path)
    # Lettering hugging the bubble's left edge: text placed there would have to be tiny.
    with Image.open(page["source_path"]) as source:
        moved = source.copy()
    draw = ImageDraw.Draw(moved)
    draw.rectangle((45, 45, 96, 71), fill="white")
    draw.rectangle((27, 64, 39, 76), fill="black")
    moved.save(page["source_path"])
    page["regions"][0]["bbox"] = [22, 60, 44, 80]
    page["regions"][0]["translation"]["text"] = "A longer line that needs the middle"
    report = render_page(page, tmp_path / "out", config())
    assert report["status"] == "auto_passed", report
    assert report["regions"][0]["placement"] == "bubble"
    changed = np.any(image_array(report["output_path"]) != image_array(page["source_path"]), axis=2)
    assert not np.any(changed & (np.array(bubble) == 0))


class FixedWidthFont:
    """Every character is 10 px wide, so wrapping can be tested without a CJK font file."""

    def getlength(self, text):
        return 10 * len(text)


def test_line_breaks_copied_from_the_source_lettering_are_dropped():
    # Seen on a real chapter: the model mirrored the narrow English lines, so half of all
    # translations arrived cut into two- to four-character lines.
    assert _reflow("我昨天\n去了\n圖書館，\n借了\n三本書。") == "我昨天去了圖書館，借了三本書。"
    # Separate sentences keep their break; Latin words keep a space between them.
    assert _reflow("第一句。\n第二句！") == "第一句。\n第二句！"
    assert _reflow("Example\nName") == "Example Name"


def test_wrapping_never_starts_a_line_with_closing_punctuation():
    lines = _wrap("一二三，四五六。", FixedWidthFont(), 30)
    assert lines == ["一二三，", "四五六。"]


def test_wrapping_does_not_leave_one_character_on_the_last_line():
    assert _wrap("一二三四五六七", FixedWidthFont(), 30) == ["一二三", "四五", "六七"]
    assert _wrap("一二三四五六七。", FixedWidthFont(), 30) == ["一二三", "四五", "六七。"]


def test_missing_cjk_font_keeps_original(tmp_path):
    page = make_page(tmp_path)
    page["regions"][0]["translation"]["text"] = "你好"
    report = render_page(page, tmp_path / "out", config())
    assert report["issues"][0]["code"] == "font_error"
    assert np.array_equal(image_array(report["output_path"]), image_array(page["source_path"]))


def test_rerender_starts_from_original_and_cbz_is_deterministic(tmp_path):
    page = make_page(tmp_path)
    report = render_page(page, tmp_path / "out", config())
    first = Path(report["output_path"]).read_bytes()
    report = render_page(page, tmp_path / "out", config())
    assert Path(report["output_path"]).read_bytes() == first
    path = Path(report["output_path"])
    one = export_cbz([path, path], tmp_path / "one.cbz")
    two = export_cbz([path, path], tmp_path / "two.cbz")
    assert one.read_bytes() == two.read_bytes()
    with zipfile.ZipFile(one) as archive:
        assert archive.namelist() == ["00001.png", "00002.png"]


def test_bad_mask_dimensions_and_page_dimensions_are_rejected(tmp_path):
    page = make_page(tmp_path)
    mask_path = tmp_path / "small_mask.png"
    Image.new("L", (100, 100), 255).save(mask_path)
    page["regions"][0]["mask_path"] = str(mask_path)
    report = render_page(page, tmp_path / "badmask", config())
    assert report["issues"][0]["code"] == "unsafe_mask"
    page["width"] = 200
    report = render_page(page, tmp_path / "baddims", config())
    assert report["issues"][0]["code"] == "coordinate_mismatch"


def test_translation_cannot_overwrite_source(tmp_path):
    page = make_page(tmp_path)
    source = tmp_path / "page001.translated.png"
    Path(page["source_path"]).rename(source)
    page["source_path"] = str(source)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="overwrite the source"):
        render_page(page, tmp_path, config())
    assert source.read_bytes() == before


def _full_page_morph(mask, radius, dilate):
    operation = ImageFilter.MaxFilter if dilate else ImageFilter.MinFilter
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(operation(2 * radius + 1))) > 127


@pytest.mark.parametrize("dilate", [True, False])
@pytest.mark.parametrize("radius", [1, 3, 8])
def test_local_morphology_matches_full_page_filter(radius, dilate):
    rng = np.random.default_rng(radius)
    masks = [np.zeros((60, 50), dtype=bool), np.ones((60, 50), dtype=bool),
             np.pad(np.ones((5, 5), dtype=bool), ((0, 55), (0, 45))),   # top-left corner
             np.pad(np.ones((5, 5), dtype=bool), ((55, 0), (45, 0)))]   # bottom-right corner
    for _ in range(25):
        mask = np.zeros((60, 50), dtype=bool)
        top, left = rng.integers(0, 60), rng.integers(0, 50)
        mask[top:top + rng.integers(1, 30), left:left + rng.integers(1, 30)] = True
        masks.append(mask & (rng.random(mask.shape) > 0.3))  # Ragged, glyph-like; may touch borders.
    for mask in masks:
        assert np.array_equal(_morph(mask, radius, dilate), _full_page_morph(mask, radius, dilate))


def test_traditional_chinese_font_can_render_when_available(tmp_path):
    font = Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc")
    if not font.exists():
        pytest.skip("Optional system Noto CJK font is unavailable.")
    page = make_page(tmp_path)
    page["regions"][0]["translation"]["text"] = "臺灣繁體中文測試"
    report = render_page(page, tmp_path / "out", config(font_path=str(font), font_index=3))
    assert report["status"] == "auto_passed", report
    assert report["regions"][0]["overflow_pixels"] == 0
