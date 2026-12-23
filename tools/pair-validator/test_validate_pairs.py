#!/usr/bin/env python
"""Тесты FACE-VALIDATOR-01 validate_pairs.py.

Запуск: python3 -B -W error::ResourceWarning \
    -m unittest -q test_validate_pairs

Все сценарии строятся в tempdir; старые изображения и манифесты не трогаются.
"""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

import validate_pairs


H, W = 8, 8


def make_input():
    """RGB 8x8, значения 100..200 (максимум < 255)."""
    rng = np.random.default_rng(42)
    arr = rng.integers(100, 201, size=(H, W, 3), dtype=np.uint8)
    return arr


def make_mask():
    """Слева ядро (255), справа фон (0), посередине промежуточные значения."""
    m = np.zeros((H, W), dtype=np.uint8)
    m[:, :4] = 255
    m[:, 4:6] = 128
    return m


def sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    """Чтение файла с гарантированным закрытием дескриптора."""
    with open(path, "rb") as f:
        return f.read()


class Scenario:
    """Собирает временный root с положительным примером и манифестом."""

    def __init__(self, base):
        self.base = base
        self.root = os.path.join(base, "root")
        os.makedirs(os.path.join(self.root, "src"), exist_ok=True)
        self.in_arr = make_input()
        self.mask = make_mask()
        # Цель по умолчанию: осветление ядра на +30, фон не трогаем, без клипа.
        self.tg_arr = self.in_arr.copy()
        self.tg_arr[:, :4] = np.clip(self.in_arr[:, :4].astype(int) + 30, 0, 250).astype(np.uint8)
        self._save("src/x.png", self.in_arr)
        self._save("src/mask.png", self.mask, mode="L")
        self._save("src/curve50.png", self.tg_arr)
        self.records = []
        self._add_record("s1", "train", "identity", "src/x.png", "src/x.png",
                         source_sha="a" * 64)
        self._add_record("s1", "train", "curve50", "src/x.png", "src/curve50.png",
                         source_sha="a" * 64)
        self.manifest = os.path.join(base, "manifest.jsonl")
        self.write_manifest()

    def _save(self, relpath, arr, mode="RGB"):
        path = os.path.join(self.root, relpath)
        Image.fromarray(arr, mode=mode).save(path)

    def _file_sha(self, relpath):
        with open(os.path.join(self.root, relpath), "rb") as f:
            return sha256_bytes(f.read())

    def _add_record(self, source_id, split, variant, input_rel, target_rel,
                    mask_rel="src/mask.png", source_sha=None,
                    nested_source_sha=None):
        rec = {
            "source_id": source_id,
            "split": split,
            "variant": variant,
            "q": "Осветли лицо, сохрани фон.",
            "manual_review": "accepted",
            "input": input_rel,
            "target": target_rel,
            "mask": mask_rel,
            "sha256": {
                "input": self._file_sha(input_rel),
                "target": self._file_sha(target_rel),
                "mask": self._file_sha(mask_rel),
            },
        }
        if source_sha is not None:
            rec["source_sha256"] = source_sha
        if nested_source_sha is not None:
            rec["sha256"]["source"] = nested_source_sha
        self.records.append(rec)
        return rec

    def write_manifest(self):
        with open(self.manifest, "w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def run(self):
        return validate_pairs.main(["--root", self.root, "--manifest", self.manifest])


class TestValidatePairs(unittest.TestCase):

    def test_positive_case(self):
        with tempfile.TemporaryDirectory() as base:
            sc = Scenario(base)
            rc = sc.run()
            self.assertEqual(rc, 0)

    def test_positive_nested_source_format(self):
        """Хеш оригинала во вложенном формате sha256.source принимается."""
        with tempfile.TemporaryDirectory() as base:
            sc = Scenario(base)
            for rec in sc.records:
                rec.pop("source_sha256", None)
                rec["sha256"]["source"] = "a" * 64
            sc.write_manifest()
            self.assertEqual(sc.run(), 0)

    def test_positive_both_source_fields_agree(self):
        """Обе формы хеша оригинала с одинаковым значением принимаются."""
        with tempfile.TemporaryDirectory() as base:
            sc = Scenario(base)
            for rec in sc.records:
                rec["sha256"]["source"] = rec["source_sha256"]
            sc.write_manifest()
            self.assertEqual(sc.run(), 0)

    def test_negative_cases(self):
        cases = {
            "изменение_вне_маски": self._case_change_outside_mask,
            "клиппинг_ядра": self._case_clipping,
            "неверный_sha": self._case_bad_sha,
            "утечка_split_по_source_id": self._case_split_leak_source_id,
            "утечка_по_source_sha256": self._case_split_leak_source_sha,
            "утечка_по_nested_source_sha": self._case_split_leak_nested_source_sha,
            "конфликт_полей_оригинала": self._case_conflict_source_fields,
            "неверный_формат_оригинала": self._case_bad_source_sha_format,
            "путь_с_dvac": self._case_dotdot_escape,
            "symlink_побеги": self._case_symlink_escape,
            "пустой_манифест": self._case_empty_manifest,
            "несовпадение_картинок": self._case_image_mismatch,
            "пустое_поле_q": self._case_empty_q,
            "дубликат_пары": self._case_duplicate_pair,
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as base:
                    sc = Scenario(base)
                    case(sc)
                    rc = sc.run()
                    self.assertNotEqual(rc, 0, f"сценарий {name} должен быть отклонён")

    # ---- негативные сценарии ----

    def _case_change_outside_mask(self, sc):
        tg = sc.tg_arr.copy()
        tg[:, 7] = 1  # пиксель фона (M==0) изменён
        sc._save("src/curve50.png", tg)
        rec = sc.records[1]
        rec["sha256"]["target"] = sc._file_sha("src/curve50.png")
        sc.write_manifest()

    def _case_clipping(self, sc):
        tg = sc.tg_arr.copy()
        tg[0, 0] = [255, 255, 255]  # ядро, вход < 255 -> новый клип
        sc._save("src/curve50.png", tg)
        rec = sc.records[1]
        rec["sha256"]["target"] = sc._file_sha("src/curve50.png")
        sc.write_manifest()

    def _case_bad_sha(self, sc):
        sc.records[1]["sha256"]["target"] = "f" * 64
        sc.write_manifest()

    def _case_split_leak_source_id(self, sc):
        sc._add_record("s1", "test", "curve", "src/x.png", "src/curve50.png",
                       source_sha="a" * 64)
        sc.write_manifest()

    def _case_split_leak_source_sha(self, sc):
        # другой source_id, тот же source_sha256, другой раздел
        sc._add_record("s2", "test", "curve", "src/x.png", "src/curve50.png",
                       source_sha="a" * 64)
        sc.write_manifest()

    def _case_split_leak_nested_source_sha(self, sc):
        # Вложенный формат: другой source_id, тот же sha256.source, другой раздел.
        for rec in sc.records:
            rec.pop("source_sha256", None)
            rec["sha256"]["source"] = "a" * 64
        sc._add_record("s2", "test", "curve", "src/x.png", "src/curve50.png",
                       nested_source_sha="a" * 64)
        sc.write_manifest()

    def _case_conflict_source_fields(self, sc):
        # Обе формы хеша оригинала присутствуют и противоречат друг другу.
        rec = sc.records[0]
        rec["sha256"]["source"] = "b" * 64  # при top-level "a"*64 — конфликт
        sc.write_manifest()

    def _case_bad_source_sha_format(self, sc):
        # Поле хеша оригинала присутствует, но значение не похоже на sha256.
        rec = sc.records[0]
        rec.pop("source_sha256", None)
        rec["sha256"]["source"] = "z" * 64
        sc.write_manifest()

    def _case_dotdot_escape(self, sc):
        outside = os.path.join(sc.base, "outside.png")
        Image.fromarray(make_input()).save(outside)
        rec = sc.records[0]
        rec["input"] = "../outside.png"
        rec["sha256"]["input"] = sha256_bytes(read_bytes(outside))
        sc.write_manifest()

    def _case_symlink_escape(self, sc):
        outside_dir = os.path.join(sc.base, "outside")
        os.makedirs(outside_dir, exist_ok=True)
        outside = os.path.join(outside_dir, "x.png")
        Image.fromarray(make_input()).save(outside)
        link = os.path.join(sc.root, "src", "link.png")
        os.symlink(outside, link)
        rec = sc.records[0]
        rec["input"] = "src/link.png"
        rec["sha256"]["input"] = sha256_bytes(read_bytes(outside))
        sc.write_manifest()

    def _case_empty_manifest(self, sc):
        open(sc.manifest, "w").close()

    def _case_image_mismatch(self, sc):
        small = sc.tg_arr[:4, :4]
        sc._save("src/curve50.png", small)
        rec = sc.records[1]
        rec["sha256"]["target"] = sc._file_sha("src/curve50.png")
        sc.write_manifest()

    def _case_empty_q(self, sc):
        sc.records[0]["q"] = "   "
        sc.write_manifest()

    def _case_duplicate_pair(self, sc):
        sc._add_record("s1", "train", "curve50", "src/x.png", "src/curve50.png",
                       source_sha="a" * 64)
        sc.write_manifest()


if __name__ == "__main__":
    unittest.main(verbosity=2)
