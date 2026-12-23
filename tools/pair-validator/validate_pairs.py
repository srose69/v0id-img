#!/usr/bin/env python
"""FACE-VALIDATOR-01 — переносимый приёмочный валидатор JSONL-пар для пилота
редактирования PhotoCraft/v0id-img (без обучения, без сети, без GPU).

Запуск:
    python3 -B validate_pairs.py --root DIR --manifest FILE [--manifest FILE ...]

Контракт записи (одна строка JSONL):
    source_id   — непустая строка
    split       — train | dev | test
    variant     — identity | curve50 | curve
    q           — непустая строка (текст запроса)
    manual_review — provisional_accept | accepted
    input/target/mask — относительные пути от --root (внутри root, в т.ч. через symlinks)
    sha256      — объект с хешами input (ключ "input" или "x"), target, mask
                  и, необязательно, ключом "source" (хеш оригинала-исходника)
    source_sha256 — необязательный хеш оригинала на верхнем уровне. Поддерживаются
                  обе формы (верхний уровень и вложенный sha256.source); при
                  наличии обеих и расхождении значений — отказ

Проверки на каждую строку:
  * наличие и непустота обязательных полей (отказы по полям не смешиваются
    с отказами по содержанию);
  * допустимые значения split/variant/manual_review;
  * пути относительные, без "..", разрешаются внутри --root даже через symlinks;
  * sha256 файлов input/target/mask совпадает с записанным;
  * вход и цель — режим RGB, маска — режим L, одинаковые размеры;
  * маска содержит фон (M==0) и ядро (M>=230);
  * пиксели фона (M==0) идентичны между input и target;
  * variant=identity: input и target совпадают побайтово по пикселям;
  * для остальных вариантов: число новых клипнутых пикселей ядра равно нулю
    (определение клипа: max(target)=255 и max(input)<255 по пикселю);
  * уникальность пары (source_id, variant);
  * source_id не встречается в разных разделах;
  * хеш оригинала (source_sha256 и/или sha256.source): при наличии — корректный
    формат sha256; при наличии обоих полей значения не противоречат друг другу;
    одинаковый хеш не пересекает разделы, независимо от source_id.

Код возврата 0 только если набор записей непустой и все проверки пройдены.
В отчётах — только basename/id и сводка, без абсолютных путей.

ВАЖНО: визуальная приёмка качества (артефакты, естественность ретуши) и права
на изображения алгоритмом НЕ проверяются — это остаётся на ручном этапе.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

SPLITS = ("train", "dev", "test")
VARIANTS = ("identity", "curve50", "curve")
REVIEW_STATUSES = ("provisional_accept", "accepted")
CORE_THRESHOLD = 230

REQUIRED_FIELDS = ("input", "target", "mask", "variant", "q", "split",
                   "source_id", "sha256", "manual_review")
STRING_FIELDS = ("input", "target", "mask", "q", "split", "source_id",
                 "variant", "manual_review")
INPUT_SHA_KEYS = ("input", "x")
TARGET_SHA_KEYS = ("target",)
MASK_SHA_KEYS = ("mask",)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_inside_root(root_real, relpath):
    """Вернуть абсолютный путь внутри root или (None, причина отказа).

    Отказ: абсолютный путь, лексический уход '..', выход реального пути
    (с учётом symlink-разрешения) за пределы root.
    """
    if os.path.isabs(relpath):
        return None, "абсолютный путь вместо относительного"
    norm = os.path.normpath(relpath)
    if norm == ".." or norm.startswith(".." + os.sep):
        return None, "путь уходит наверх через '..'"
    candidate = os.path.realpath(os.path.join(root_real, norm))
    if candidate != root_real and not candidate.startswith(root_real + os.sep):
        return None, "путь выходит за пределы root (в т.ч. через symlink)"
    return candidate, None


def _pick_sha(sha_obj, keys, field_label):
    """Вернуть записанный хеш по одному из допустимых ключей или None."""
    for key in keys:
        value = sha_obj.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _is_sha256_hex(value):
    """True, если значение похоже на hex-представление sha256."""
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value.lower()))


def _validate_record(record, line_no, root_real, failures):
    """Проверить одну запись; вернуть словарь полей или None при отказах по полям."""
    tag = None
    if not isinstance(record, dict):
        failures.append(f"строка {line_no}: запись не является JSON-объектом")
        return None

    # 1. Поля: наличие и непустота (отказы по пустым полям отдельно).
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    empty = []
    for f in STRING_FIELDS:
        if f in record:
            if not isinstance(record[f], str) or not record[f].strip():
                empty.append(f)
    non_str = [f for f in STRING_FIELDS if f in record and not isinstance(record[f], str)]
    if missing or empty or non_str:
        source_id = record.get("source_id") if isinstance(record.get("source_id"), str) else "?"
        tag = source_id.strip() or "?"
        for f in missing:
            failures.append(f"строка {line_no} [{tag}]: отсутствует поле '{f}'")
        for f in empty:
            failures.append(f"строка {line_no} [{tag}]: поле '{f}' пустое или не строка")
        for f in non_str:
            failures.append(f"строка {line_no} [{tag}]: поле '{f}' не является строкой")
        return None

    source_id = record["source_id"].strip()
    tag = source_id
    rel_input = record["input"].strip()
    rel_target = record["target"].strip()
    rel_mask = record["mask"].strip()
    variant = record["variant"].strip()
    split = record["split"].strip()
    review = record["manual_review"].strip()

    # 2. Допустимые значения.
    if split not in SPLITS:
        failures.append(f"строка {line_no} [{tag}]: недопустимый split '{split}'")
    if variant not in VARIANTS:
        failures.append(f"строка {line_no} [{tag}]: недопустимый variant '{variant}'")
    if review not in REVIEW_STATUSES:
        failures.append(f"строка {line_no} [{tag}]: недопустимый manual_review '{review}'")

    # 3. sha256: объект и три хеша.
    sha_obj = record["sha256"]
    if not isinstance(sha_obj, dict):
        failures.append(f"строка {line_no} [{tag}]: поле 'sha256' не является объектом")
        return None
    sha_input = _pick_sha(sha_obj, INPUT_SHA_KEYS, "input")
    sha_target = _pick_sha(sha_obj, TARGET_SHA_KEYS, "target")
    sha_mask = _pick_sha(sha_obj, MASK_SHA_KEYS, "mask")
    for label, value in (("input", sha_input), ("target", sha_target), ("mask", sha_mask)):
        if value is None:
            failures.append(f"строка {line_no} [{tag}]: в 'sha256' нет хеша для {label}")
        elif not _is_sha256_hex(value):
            failures.append(f"строка {line_no} [{tag}]: хеш {label} не похож на sha256")

    # 3b. Хеш оригинала: верхний уровень source_sha256 и/или вложенный
    # sha256.source. Поддерживаются обе формы; при противоречии — отказ.
    sources = []
    top_source = record.get("source_sha256")
    if top_source is not None:
        if not isinstance(top_source, str) or not top_source.strip():
            failures.append(f"строка {line_no} [{tag}]: поле 'source_sha256' пустое или не строка")
        elif not _is_sha256_hex(top_source):
            failures.append(f"строка {line_no} [{tag}]: 'source_sha256' не похож на sha256")
        else:
            sources.append(top_source.strip().lower())
    nested_source = sha_obj.get("source")
    if nested_source is not None:
        if not isinstance(nested_source, str) or not nested_source.strip():
            failures.append(f"строка {line_no} [{tag}]: поле 'sha256.source' пустое или не строка")
        elif not _is_sha256_hex(nested_source):
            failures.append(f"строка {line_no} [{tag}]: 'sha256.source' не похож на sha256")
        else:
            sources.append(nested_source.strip().lower())
    if len(sources) == 2 and sources[0] != sources[1]:
        failures.append(f"строка {line_no} [{tag}]: конфликт хешей оригинала: "
                        f"'source_sha256' и 'sha256.source' не совпадают")
        source_sha = None
    elif sources:
        source_sha = sources[0]
    else:
        source_sha = None

    # 4. Пути внутри root.
    paths = {}
    for label, relpath in (("input", rel_input), ("target", rel_target), ("mask", rel_mask)):
        resolved, reason = _resolve_inside_root(root_real, relpath)
        if resolved is None:
            failures.append(f"строка {line_no} [{tag}]: путь {label} "
                            f"'{os.path.basename(relpath)}' — {reason}")
        else:
            paths[label] = resolved

    # 5. Exist + хеши + изображение + пиксели.
    files_ok = True
    for label, relpath in (("input", rel_input), ("target", rel_target), ("mask", rel_mask)):
        if label not in paths:
            files_ok = False
            continue
        if not os.path.isfile(paths[label]):
            failures.append(f"строка {line_no} [{tag}]: файл {label} "
                            f"'{os.path.basename(relpath)}' не найден")
            files_ok = False

    if files_ok:
        expected = {"input": sha_input, "target": sha_target, "mask": sha_mask}
        basenames = {"input": rel_input, "target": rel_target, "mask": rel_mask}
        actual = {label: _sha256_file(paths[label]) for label in paths}
        for label in ("input", "target", "mask"):
            exp = expected[label]
            if isinstance(exp, str) and len(exp) == 64 and actual[label] != exp.lower():
                failures.append(f"строка {line_no} [{tag}]: sha256 {label} "
                                f"'{os.path.basename(basenames[label])}' не совпадает")

        try:
            with (Image.open(paths["input"]) as in_im,
                  Image.open(paths["target"]) as tg_im,
                  Image.open(paths["mask"]) as mk_im):
                in_mode, tg_mode, mk_mode = in_im.mode, tg_im.mode, mk_im.mode
                in_arr = np.asarray(in_im)
                tg_arr = np.asarray(tg_im)
                mk_arr = np.asarray(mk_im)
        except Exception:
            failures.append(f"строка {line_no} [{tag}]: не удалось прочитать изображения")
            return None

        if in_mode != "RGB" or tg_mode != "RGB":
            failures.append(f"строка {line_no} [{tag}]: input/target должны быть RGB "
                            f"(есть {in_mode}/{tg_mode})")
        if mk_mode != "L":
            failures.append(f"строка {line_no} [{tag}]: маска должна быть в режиме L (есть {mk_mode})")
        if in_arr.ndim != 3 or in_arr.shape[2] != 3 or tg_arr.shape != in_arr.shape:
            failures.append(f"строка {line_no} [{tag}]: размер/форма input и target не совпадают")
        elif mk_arr.shape != in_arr.shape[:2]:
            failures.append(f"строка {line_no} [{tag}]: размер маски не совпадает с input/target")
        else:
            _check_pixels(record, line_no, tag, variant, in_arr, tg_arr, mk_arr, failures)

    return {"source_id": source_id, "split": split, "variant": variant,
            "source_sha": source_sha}


def _check_pixels(record, line_no, tag, variant, in_arr, tg_arr, mk_arr, failures):
    bg = mk_arr == 0
    core = mk_arr >= CORE_THRESHOLD
    if not bg.any():
        failures.append(f"строка {line_no} [{tag}]: в маске нет фона (M==0)")
    if not core.any():
        failures.append(f"строка {line_no} [{tag}]: в маске нет ядра (M>={CORE_THRESHOLD})")

    # M==0 пиксели идентичны.
    if bg.any() and np.any(in_arr[bg] != tg_arr[bg]):
        failures.append(f"строка {line_no} [{tag}]: пиксели фона (M==0) изменены")

    if variant == "identity":
        # Побайтовое совпадение по пикселям.
        if not np.array_equal(in_arr, tg_arr):
            failures.append(f"строка {line_no} [{tag}]: variant=identity, но input и target не идентичны")
    else:
        # Новые клипнутые пиксели ядра: ноль (максимум по каналу).
        clip = core & (tg_arr.max(axis=-1) == 255) & (in_arr.max(axis=-1) < 255)
        if clip.any():
            failures.append(f"строка {line_no} [{tag}]: ядро содержит новые клипнутые пиксели "
                            f"({int(clip.sum())} шт.)")


def validate(root, manifests):
    """Проверить все манифесты; вернуть (кол-во записей, список отказов)."""
    failures = []
    root_real = os.path.realpath(root)
    if not os.path.isdir(root_real):
        return 0, [f"root '{os.path.basename(root_real) or root}' не является каталогом"]

    records = []
    for manifest in manifests:
        if not os.path.isfile(manifest):
            failures.append(f"манифест '{os.path.basename(manifest)}' не найден")
            continue
        try:
            with open(manifest, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            failures.append(f"манифест '{os.path.basename(manifest)}' не читается")
            continue
        for i, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                failures.append(f"манифест '{os.path.basename(manifest)}' строка {i}: невалидный JSON")
                continue
            rec = _validate_record(record, i, root_real, failures)
            if rec is not None:
                records.append(rec)

    if not records:
        failures.append("пустой набор: ни одной валидной записи")
        return 0, failures

    # Уникальность пары (source_id, variant).
    seen_pairs = {}
    for rec in records:
        key = (rec["source_id"], rec["variant"])
        if key in seen_pairs:
            failures.append(f"дубликат пары source_id+variant: '{rec['source_id']}'/'{rec['variant']}'")
        seen_pairs[key] = True

    # source_id не пересекается между разделами.
    split_by_source = {}
    for rec in records:
        prev = split_by_source.setdefault(rec["source_id"], rec["split"])
        if prev != rec["split"]:
            failures.append(f"source_id '{rec['source_id']}' встречается в разделах '{prev}' и '{rec['split']}'")

    # Одинаковый хеш оригинала (любая из поддерживаемых форм) не пересекает
    # разделы, независимо от source_id.
    split_by_sha = {}
    for rec in records:
        sha = rec.get("source_sha")
        if not sha:
            continue
        prev = split_by_sha.setdefault(sha, rec["split"])
        if prev != rec["split"]:
            failures.append(f"хеш оригинала '{sha[:12]}…' пересекает разделы "
                            f"'{prev}' и '{rec['split']}'")

    return len(records), failures


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Приёмка JSONL-пар input/target/mask для пилота PhotoCraft/v0id-img")
    parser.add_argument("--root", required=True, help="каталог, относительно которого разрешаются пути")
    parser.add_argument("--manifest", action="append", required=True,
                        help="JSONL-манифест (можно указывать несколько раз)")
    args = parser.parse_args(argv)

    count, failures = validate(args.root, args.manifest)
    for msg in failures:
        print(f"ОТКАЗ: {msg}")
    if failures:
        print(f"ИТОГ: {count} записей проверено, отказов: {len(failures)} — НЕ ПРИНЯТО")
        return 1
    print(f"ИТОГ: {count} записей, отказов: 0 — ПРИНЯТО "
          "(визуальная приёмка и права алгоритмом не проверяются)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
