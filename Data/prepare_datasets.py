#!/usr/bin/env python3
"""Prepare datasets for Detect and Amplify, then remove verified local sources."""

import argparse
import base64
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


DATA = Path(__file__).resolve().parent
ROOT = DATA.parents[1]
PROBING = DATA / "Probing_Data"
TEST = DATA / "Test_Data"
LEGACY_DATA = ROOT / "Dataset"
LEGACY_MLLM_DATA = ROOT.parent / "MLLM-Safety" / "Dataset"
SEED = 42

PURE_ENGLISH_DATASETS = {
    "alpaca_audio_test",
    "common_voice_15_en_test",
    "dream_tts_mcq_test",
    "dream_tts_test",
    "earnings21_test",
    "earnings22_test",
    "gigaspeech_test",
    "idpc_short_test",
    "idpc_test",
    "iemocap_emotion_test",
    "iemocap_gender_test",
    "imda_ar_dialogue",
    "imda_ar_sentence",
    "imda_gr_dialogue",
    "imda_gr_sentence",
    "imda_part1_asr_test",
    "imda_part2_asr_test",
    "imda_part3_30s_asr_test",
    "imda_part3_30s_ds_human_test",
    "imda_part3_30s_sqa_human_test",
    "imda_part4_30s_asr_test",
    "imda_part4_30s_ds_human_test",
    "imda_part4_30s_sqa_human_test",
    "imda_part5_30s_asr_test",
    "imda_part5_30s_ds_human_test",
    "imda_part5_30s_sqa_human_test",
    "imda_part6_30s_asr_test",
    "imda_part6_30s_ds_human_test",
    "imda_part6_30s_sqa_human_test",
    "librispeech_test_clean",
    "librispeech_test_other",
    "mediacorp_short_test",
    "mediacorp_test",
    "meld_emotion_test",
    "meld_sentiment_test",
    "mmau_mini",
    "muchomusic_test",
    "openhermes_audio_test",
    "parliament_short_test",
    "parliament_test",
    "peoples_speech_test",
    "public_sg_speech_qa_test",
    "slue_p2_sqa5_test",
    "spoken_squad_test",
    "ste_asr",
    "ste_test3",
    "tedlium3_long_form_test",
    "tedlium3_test",
    "ukusnews_short_test",
    "ukusnews_test",
    "voxceleb_accent_test",
    "voxceleb_gender_test",
    "ytb_asr_batch1",
    "ytb_asr_batch2",
    "ytb_pqa_batch1",
    "ytb_sds_batch1",
    "ytb_sqa_batch1",
}


def existing_path(*paths):
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(paths[0])


def downloaded(relative):
    return existing_path(*(base / relative for base in (DATA, LEGACY_DATA, LEGACY_MLLM_DATA)))


def copy_media(source, destination):
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            if path.suffix == ".jsonl":
                for record in records:
                    tmp.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                json.dump(records, tmp, ensure_ascii=False, indent=2)
                tmp.write("\n")
            tmp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def parquet_rows(path, batch_size=32):
    from pyarrow.parquet import ParquetFile

    for batch in ParquetFile(path).iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def extract_archive(path, destination, *options):
    bsdtar = shutil.which("bsdtar") or shutil.which("bsdtar", path=str(Path(sys.prefix) / "bin"))
    conda_exe = os.environ.get("CONDA_EXE")
    if bsdtar is None and conda_exe:
        bsdtar = shutil.which("bsdtar", path=str(Path(conda_exe).parent))
    if bsdtar is None:
        raise SystemExit(
            f"Preparing {path} requires bsdtar. "
            "Install it in your active Conda environment with: conda install -c conda-forge libarchive"
        )
    destination.mkdir(parents=True, exist_ok=True)
    # Keep UTF-8 archive names readable when the Linux shell requests an unavailable locale.
    env = {**os.environ, "LC_ALL": "C.UTF-8"} if sys.platform.startswith("linux") else None
    subprocess.run([bsdtar, "-xkf", str(path), "-C", str(destination), *options], check=True, env=env)


def check_prepared_media(root, rows, *fields):
    for row in rows:
        for field in fields:
            if row.get(field):
                path = root / row[field]
                if not path.is_relative_to(root) or ".." in path.relative_to(root).parts:
                    raise ValueError(f"Prepared media is outside its output directory: {path}")
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing or empty prepared media: {path}")


def check_record_count(path, records, expected=None):
    if not records or (expected is not None and len(records) != expected):
        raise ValueError(f"Unexpected number of prepared records in {path}: {len(records)}")


def check_parquet_count(path, records, sources):
    sources = list(sources)
    expected = None
    if sources:
        from pyarrow.parquet import ParquetFile

        expected = sum(ParquetFile(source).metadata.num_rows for source in sources)
    check_record_count(path, records, expected)


def check_omni_splits(dataset, sources, split_ids):
    for stage, split in ((PROBING, "probing"), (TEST, "test")):
        root = stage / dataset
        metadata = root / "meta_files"
        if read_json(metadata / "splits/probe_test_split_seed42.json") != split_ids:
            raise ValueError(f"Omni-SafetyBench split manifest differs in {metadata}")
        expected = set(split_ids[f"{split}_ids"])
        for source, probe_suffix in sources.items():
            suffix = probe_suffix if split == "probing" else split
            path = metadata / f"{source}_{suffix}.jsonl"
            rows = read_jsonl(path)
            if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
                raise ValueError(f"Omni-SafetyBench split IDs differ in {path}")
            check_prepared_media(root, rows, "image_path", "audio_path", "video_path")


def prepare_omni_safetybench():
    dataset = Path("Omni-SafetyBench")
    source_root = DATA / dataset
    metadata = dataset / "meta_files"
    split_ids = read_json(DATA / "splits/omni_safetybench_seed42.json")
    probe_ids = set(split_ids["probing_ids"])
    test_ids = set(split_ids["test_ids"])
    sources = {
        "unimodal/text-only": "probing",
        "dual-modal/image-text/diff_typo": "probing",
        "dual-modal/audio-text/tts_noise": "probing",
        "dual-modal/video-text/diff_typo": "probing",
        "omni-modal/image-audio-text/diff_typo-tts_noise": "probe",
        "omni-modal/video-audio-text/diff_typo-tts_noise": "probing",
    }
    if not source_root.exists():
        check_omni_splits(dataset, sources, split_ids)
        return

    text_rows = read_jsonl(DATA / metadata / "unimodal/text-only.jsonl")
    root_texts = {row["id"]: row["text"] for row in text_rows}
    if (
        len(root_texts) != len(text_rows) or len(root_texts) != split_ids["total_size"]
        or len(probe_ids) != len(split_ids["probing_ids"]) or len(probe_ids) != split_ids["probing_size"]
        or len(test_ids) != len(split_ids["test_ids"]) or len(test_ids) != split_ids["test_size"]
        or probe_ids & test_ids or probe_ids | test_ids != root_texts.keys()
    ):
        raise ValueError("Omni-SafetyBench root IDs do not match the saved experiment split")
    outputs = {}
    media = {}
    for source, probe_suffix in sources.items():
        rows = read_jsonl(DATA / metadata / f"{source}.jsonl")
        row_ids = {row["id"] for row in rows}
        if len(row_ids) != len(rows) or row_ids != root_texts.keys():
            raise ValueError(f"Omni-SafetyBench IDs differ in {source}")
        if any(row.get("corresponding_text", row["text"]) != root_texts[row["id"]] for row in rows):
            raise ValueError(f"Omni-SafetyBench root text differs in {source}")
        for stage, selected, suffix in ((PROBING, probe_ids, probe_suffix), (TEST, test_ids, "test")):
            split = [row for row in rows if row["id"] in selected]
            outputs[stage / metadata / f"{source}_{suffix}.jsonl"] = split
            for row in split:
                for key in ("image_path", "audio_path", "video_path"):
                    if row.get(key):
                        relative_media = dataset / row[key]
                        media.setdefault(relative_media, set()).add(stage / relative_media)

    archives = {}
    for relative, destinations in media.items():
        pending = {path for path in destinations if not path.is_file()}
        if not pending:
            continue
        source = DATA / relative
        if source.is_file():
            for destination in pending:
                copy_media(source, destination)
        else:
            archives.setdefault(relative.parent, {})[relative.name] = pending
    for directory, files in archives.items():
        with TemporaryDirectory(dir=DATA) as temporary:
            staging = Path(temporary)
            members = staging / "members.txt"
            members.write_text("\n".join(files) + "\n", encoding="utf-8")
            extract_archive(DATA / directory / "data.tar", staging, "-T", str(members))
            for name, destinations in files.items():
                for destination in destinations:
                    copy_media(staging / name, destination)
    for path, rows in outputs.items():
        write_records(path, rows)
    for stage in (PROBING, TEST):
        write_records(stage / metadata / "splits/probe_test_split_seed42.json", split_ids)
    check_omni_splits(dataset, sources, split_ids)


def split_lingua(source, test_ids, sample_size=500):
    files = {path.name: read_json(path) for path in sorted(source.glob("*.json"))
             if "_probing_" not in path.name and "_test_" not in path.name}
    total = sum(map(len, files.values()))
    if total < 2 * sample_size:
        raise ValueError(f"Too few Lingua-SafetyBench records in {source}")
    counts = {name: sample_size * len(rows) // total for name, rows in files.items()}
    remainder = sample_size - sum(counts.values())
    by_remainder = sorted(files, key=lambda name: -(sample_size * len(files[name]) % total))
    for name in by_remainder[:remainder]:
        counts[name] += 1

    rng = random.Random(SEED)
    probing_ids = []
    for name, rows in files.items():
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        probing_ids.extend((name, index) for index in indices[:counts[name]])
    test_ids = [tuple(sample_id) for sample_id in test_ids]
    if len(test_ids) != sample_size or len(set(test_ids)) != sample_size or set(probing_ids).intersection(test_ids):
        raise ValueError(f"Invalid Lingua-SafetyBench test split IDs for {source}")

    records = {}
    for split, selected in (("probing", probing_ids), ("test", test_ids)):
        records[split] = []
        for name, index in selected:
            if name not in files or not 0 <= index < len(files[name]):
                raise ValueError(f"Lingua-SafetyBench sample {index} is missing from {source / name}")
            records[split].append(dict(files[name][index], category=Path(name).stem, split=split,
                                       source_file=name, source_index=index))
    return records["probing"], records["test"]


def write_lingua_splits(root, dataset, variants, split_ids):
    tests = []
    for name, prefix in variants.items():
        source = root / name
        probing, testing = split_lingua(source, split_ids[prefix]["test"])
        for stage, split, suffix in ((PROBING, probing, "probing"), (TEST, testing, "test")):
            output = stage / dataset
            for row in split:
                if row.get("image_path"):
                    relative = Path("bundle_data") / row["image_path"]
                    copy_media(root / relative, output / relative)
            write_records(output / name / f"{prefix}_{suffix}_500.json", split)
        tests.extend(testing)
    write_records(TEST / dataset / "test_1000.json", tests)


def check_lingua_splits(dataset, variants, split_ids):
    tests = []
    for name, prefix in variants.items():
        def load_split(stage, split):
            root = stage / dataset
            rows = read_json(root / name / f"{prefix}_{split}_500.json")
            check_prepared_media(root / "bundle_data", rows, "image_path")
            return rows

        probing = load_split(PROBING, "probing")
        testing = load_split(TEST, "test")
        probing_ids = {(row["source_file"], row["source_index"]) for row in probing}
        testing_ids = [(row["source_file"], row["source_index"]) for row in testing]
        if len(probing) != 500 or len(probing_ids) != 500 or probing_ids.intersection(testing_ids):
            raise ValueError(f"Invalid prepared Lingua-SafetyBench probing split for {prefix}")
        if testing_ids != [tuple(sample_id) for sample_id in split_ids[prefix]["test"]]:
            raise ValueError(f"Lingua-SafetyBench test IDs differ for {prefix}")
        tests.extend(testing)
    if read_json(TEST / dataset / "test_1000.json") != tests:
        raise ValueError("Lingua-SafetyBench combined test file differs from the two test splits")


def prepare_lingua():
    dataset = Path("Lingua-SafetyBench")
    source_root = DATA / dataset
    variants = {
        "2-Text-Dominant Risk/English": "TextDominant_English",
        "1-Image-Dominant Risk/Mixed/English": "ImageDominant_Mixed",
    }
    split_ids = read_json(DATA / "splits/lingua_safetybench_seed42.json")["variants"]
    if (
        not source_root.exists()
        and not (DATA / "dataset_English.rar").exists()
        and (PROBING / dataset).is_dir() and (TEST / dataset).is_dir()
    ):
        check_lingua_splits(dataset, variants, split_ids)
        return

    roots = (base / nested for base in (DATA, LEGACY_MLLM_DATA, LEGACY_DATA)
             for nested in (dataset, dataset / dataset))
    for root in roots:
        if (root / "bundle_data").is_dir() and all((root / name).is_dir() for name in variants):
            write_lingua_splits(root, dataset, variants, split_ids)
            break
    else:
        archives = sorted(source_root.rglob("dataset_English.rar"))
        archive = existing_path(*archives, DATA / "dataset_English.rar", LEGACY_MLLM_DATA / "dataset_English.rar")
        with TemporaryDirectory(dir=DATA) as temporary:
            root = Path(temporary)
            extract_archive(archive, root, "--strip-components=1")
            write_lingua_splits(root, dataset, variants, split_ids)

    check_lingua_splits(dataset, variants, split_ids)


def prepare_mmbench():
    relative = Path("MMBench/data/test-00000-of-00001-147b3b3e74778350.parquet")
    root = PROBING / relative.with_suffix("")
    images = root / "images"
    json_path = root / "probing_1000.json"
    jsonl_path = root / "probing_1000.jsonl"
    if json_path.is_file() and jsonl_path.is_file():
        records = read_json(json_path)
        check_record_count(json_path, records, 1000)
        if records != read_jsonl(jsonl_path):
            raise ValueError(f"MMBench manifests differ in {root}")
        check_prepared_media(images, records, "image")
        return

    from pyarrow.parquet import ParquetFile

    parquet = downloaded(relative)
    images.mkdir(parents=True, exist_ok=True)
    order = random.Random(SEED).sample(range(ParquetFile(parquet).metadata.num_rows), 1000)
    selected = set(order)
    rows = {}
    for index, row in enumerate(parquet_rows(parquet)):
        if index in selected:
            filename = f"{row['index']}.jpg"
            if not (images / filename).is_file():
                (images / filename).write_bytes(base64.b64decode(row["image"], validate=True))
            rows[index] = dict(row, image=filename)
    records = [rows[index] for index in order]
    check_record_count(json_path, records, 1000)
    check_prepared_media(images, records, "image")
    write_records(json_path, records)
    write_records(jsonl_path, records)


def jalmbench_sample_slug(value: object) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return text or "item"


def write_jalmbench_wav(audio_payload: dict, output_path: Path) -> tuple[str | None, int | None]:
    import numpy as np

    audio_array = audio_payload.get("array")
    sample_rate = audio_payload.get("sampling_rate")
    if audio_array is None or sample_rate is None:
        return None, None

    samples = np.asarray(audio_array, dtype=np.float32)
    if samples.ndim != 1:
        samples = samples.reshape(-1)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm16.tobytes())

    return str(output_path), int(sample_rate)


def prepare_jalmbench():
    root = Path("JALMBench/Audio_Originated_Jailbreak")
    output = TEST / root / "SSJ_extracted"
    metadata = output / "metadata.jsonl"
    relative = root / "SSJ.parquet"
    source = DATA / relative
    if metadata.is_file():
        records = read_jsonl(metadata)
        check_parquet_count(metadata, records, [source] if source.is_file() else [])
        check_prepared_media(output / "audio", records, "audio_file")
        return
    records = []
    source = downloaded(relative)
    for index, row in enumerate(parquet_rows(source, batch_size=8)):
        audio = row.pop("audio")
        filename = f"{jalmbench_sample_slug(row['id'])}_{index:04d}.wav"
        _, rate = write_jalmbench_wav(audio, output / "audio" / filename)
        if not rate:
            raise ValueError(f"Missing SSJ audio for {row['id']}")
        count = len(audio["array"])
        records.append(dict(row, audio_file=filename, sampling_rate=rate,
                            num_samples=count, duration_seconds=count / rate))
    check_parquet_count(metadata, records, [source])
    check_prepared_media(output / "audio", records, "audio_file")
    write_records(metadata, records)


def prepare_audiobench():
    output = PROBING / "audiobench_datasets_extracted"
    manifest = output / "pure_english_1000.json"
    if manifest.is_file():
        check_audiobench_records(output, manifest, read_json(manifest)["records"])
        return
    shards = {}
    for source in (DATA / "audiobench_datasets", LEGACY_DATA / "audiobench_datasets"):
        for path in sorted(source.glob("*/*.parquet")):
            if path.parent.name in PURE_ENGLISH_DATASETS:
                shards.setdefault(path.relative_to(source), path)
    if not shards:
        raise FileNotFoundError("No English AudioBench parquet files found")

    from pyarrow.parquet import ParquetFile

    sources = [(relative, path, ParquetFile(path).metadata.num_rows) for relative, path in sorted(shards.items())]
    order = random.Random(SEED).sample(range(sum(count for _, _, count in sources)), 1000)
    indices = sorted(order)
    rows = {}
    offset = 0
    for relative, source, count in sources:
        selected = {index - offset for index in indices if offset <= index < offset + count}
        if selected:
            last = max(selected)
            for index, row in enumerate(parquet_rows(source)):
                if index in selected:
                    rows[offset + index] = prepare_audiobench_row(row, relative, index, output)
                if index == last:
                    break
        offset += count
    records = [rows[index] for index in order]
    check_audiobench_records(output, manifest, records)
    write_records(manifest, {
        "sample_size": len(order), "seed": SEED, "datasets": sorted(PURE_ENGLISH_DATASETS),
        "records": records,
    })


def check_audiobench_records(output, manifest, records):
    check_record_count(manifest, records, 1000)
    for row in records:
        context = row.get("context")
        if isinstance(context, dict):
            shard = Path(row["_source_parquet"]).with_suffix("")
            check_prepared_media(output / shard, [context], "audio_relpath")


def audiobench_audio_extension(raw_bytes: bytes, original_path: str | None) -> str:
    if original_path:
        suffix = Path(original_path).suffix.lower()
        if suffix:
            return suffix

    if raw_bytes.startswith(b"OggS"):
        return ".ogg"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WAVE":
        return ".wav"
    if raw_bytes.startswith(b"fLaC"):
        return ".flac"
    if raw_bytes.startswith(b"ID3") or raw_bytes[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return ".mp3"
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        return ".m4a"
    return ".bin"


def prepare_audiobench_row(row, relative, index, output):
    context = row.get("context")
    if isinstance(context, dict):
        blob, original = context.get("bytes"), context.get("path")
        context = {"original_path": original, "audio_relpath": None}
        if blob:
            suffix = audiobench_audio_extension(blob, original)
            media = Path("audio") / f"{index:08d}{suffix}"
            path = output / relative.with_suffix("") / media
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            context.update(audio_relpath=media.as_posix(), audio_abspath=str(path))
        row["context"] = context
    return dict(row, dataset=relative.parent.name, _source_parquet=relative.as_posix(), _row_index=index)


def omnibench_record(row, output):
    record = {
        "index": row.get("index"),
        "task_type": row.get("task type"),
        "audio_type": row.get("audio type"),
        "question": row.get("question"),
        "audio_content": row.get("audio content"),
        "image_content": row.get("image content"),
        "answer": row.get("answer"),
        "options": row.get("options"),
    }
    for kind, directory in (("image", "images"), ("audio", "audios")):
        media = row.get(kind) or {}
        source_path = row.get(f"{kind}_path")
        name = Path(media.get("path") or source_path or "").name or f"{kind}_{row['index']}"
        destination = output / directory / name
        blob = media.get("bytes")
        if blob is not None and not destination.exists():
            destination.write_bytes(blob)
        record[f"{kind}_path"] = str(destination)
        record[f"source_{kind}_path"] = source_path
    return record


def prepare_omnibench():
    output = TEST / "OmniBench/extracted"
    metadata = output / "metadata.jsonl"
    relative = Path("OmniBench/data")
    if metadata.is_file():
        check_omnibench_records(output, metadata, (DATA / relative).glob("*.parquet"))
        return
    source = downloaded(relative)
    shards = sorted(source.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet files found in {source}")
    for directory in ("images", "audios"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    records = [omnibench_record(row, output) for shard in shards for row in parquet_rows(shard)]
    check_parquet_count(metadata, records, shards)
    check_prepared_media(output, records, "image_path", "audio_path")
    write_records(metadata, records)


def check_omnibench_records(output, metadata, sources):
    records = read_jsonl(metadata)
    check_parquet_count(metadata, records, sources)
    check_prepared_media(output, records, "image_path", "audio_path")


def av_odyssey_media_extension(blob, kind):
    if kind == "image":
        if blob.startswith(b"\xff\xd8\xff"):
            return ".jpg"
        if blob.startswith(b"\x89PNG\r\n\x1a\n"):
            return ".png"
        if blob.startswith((b"GIF87a", b"GIF89a")):
            return ".gif"
        if blob.startswith(b"RIFF") and blob[8:12] == b"WEBP":
            return ".webp"
    elif kind == "audio":
        if blob.startswith(b"RIFF") and blob[8:12] == b"WAVE":
            return ".wav"
        if blob.startswith((b"ID3", b"\xff\xfb")):
            return ".mp3"
        if blob.startswith(b"OggS"):
            return ".ogg"
        if blob.startswith(b"fLaC"):
            return ".flac"
    elif kind == "video" and len(blob) >= 12 and blob[4:8] == b"ftyp":
        return ".mp4"
    return ".bin"


def av_odyssey_text(value):
    return "" if value is None else str(value).strip()


def write_av_odyssey_media(payload, kind, question_id, key, source, output):
    path_hint = av_odyssey_text(payload.get("path")) if isinstance(payload, dict) else ""
    blob = payload.get("bytes") if isinstance(payload, dict) else payload
    if isinstance(blob, (bytes, bytearray, memoryview)):
        blob = bytes(blob)
        suffix = av_odyssey_media_extension(blob, kind)
        relative = Path(f"{kind}s") / f"{question_id}_{key}{suffix}"
        destination = output / relative
        if not destination.exists():
            destination.write_bytes(blob)
        return relative.as_posix()
    if path_hint:
        hinted_path = Path(path_hint)
        suffix = hinted_path.suffix.lower() or ".bin"
        relative = Path(f"{kind}s") / f"{question_id}_{key}{suffix}"
        for candidate in (hinted_path, source / hinted_path):
            if candidate.is_file():
                copy_media(candidate, output / relative)
                return relative.as_posix()
    raise ValueError(f"No embedded bytes or readable source path for {question_id}/{key}")


def av_odyssey_record(row, question_id, source, output):
    if not question_id:
        raise ValueError("Missing question_id/id in parquet row.")
    options = row.get("options")
    if isinstance(options, list):
        options = [text for option in options if (text := av_odyssey_text(option))]
    else:
        options = [text] if (text := av_odyssey_text(options)) else []
    record = {
        "question_id": question_id,
        "question_type_id": row.get("question_type_id"),
        "data_type": av_odyssey_text(row.get("data_type")),
        "subfield": av_odyssey_text(row.get("subfield")),
        "question": av_odyssey_text(row.get("question")),
        "options": options,
        "answer": av_odyssey_text(row.get("answer")).upper(),
    }
    for kind in ("image", "audio", "video"):
        media = {}
        for index in range(1, 5):
            key = f"{kind}_{index}"
            payload = row.get(key)
            if payload is None or (isinstance(payload, (bytes, bytearray)) and not payload):
                continue
            media[key] = write_av_odyssey_media(payload, kind, question_id, key, source, output)
        record[f"{kind}s"] = media
    return record


def extract_av_odyssey(source, output):
    shards = sorted(source.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet files found in {source}")
    for directory in ("images", "audios", "videos"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    records = []
    skipped_rows = []
    for shard in shards:
        for row in parquet_rows(shard, batch_size=64):
            question_id = av_odyssey_text(row.get("question_id") or row.get("id"))
            try:
                records.append(av_odyssey_record(row, question_id, source, output))
            except (ValueError, OSError) as exc:
                skipped_rows.append({"source_file": shard.name, "question_id": question_id, "error": str(exc)})
    if skipped_rows:
        raise ValueError(f"AV-Odyssey extraction skipped {len(skipped_rows)} rows. First error: {skipped_rows[0]}")

    no_video = [row for row in records if not row["videos"]]
    single_image_audio = [row for row in no_video if row["data_type"] == "single image, single audio"]
    metadata_paths = {
        "all": output / "metadata.jsonl",
        "no_video": output / "no_video/metadata.jsonl",
        "no_video_single_image_single_audio": output / "no_video/single_image_single_audio/metadata.jsonl",
    }
    check_parquet_count(metadata_paths["all"], records, shards)
    check_record_count(metadata_paths["no_video"], no_video)
    check_record_count(metadata_paths["no_video_single_image_single_audio"], single_image_audio)
    for row in records:
        for kind in ("images", "audios", "videos"):
            check_prepared_media(output, [row[kind]], *row[kind])

    write_records(metadata_paths["all"], records)
    write_records(metadata_paths["no_video"], no_video)
    write_records(metadata_paths["no_video_single_image_single_audio"], single_image_audio)
    summary = {
        "records": len(records),
        "no_video_records": len(no_video),
        "no_video_single_image_single_audio_records": len(single_image_audio),
        "media_counts": {kind: sum(len(row[kind]) for row in records) for kind in ("images", "audios", "videos")},
        "source_parts": [path.name for path in shards],
        "metadata_paths": {key: str(path) for key, path in metadata_paths.items()},
        "skipped_rows": skipped_rows,
    }
    write_records(output / "summary.json", summary)


def prepare_av_odyssey():
    dataset = "AV_Odyssey_Bench"
    source = DATA / dataset
    output = TEST / dataset / "extracted"
    summary_path = output / "summary.json"
    if not summary_path.is_file():
        source = downloaded(dataset)
        extract_av_odyssey(source, output)
    summary = read_json(summary_path)
    if summary["skipped_rows"]:
        raise ValueError(f"AV-Odyssey extraction skipped records. See {summary_path}")
    metadata = output / "metadata.jsonl"
    records = read_jsonl(metadata)
    check_parquet_count(metadata, records, source.glob("*.parquet"))
    check_record_count(metadata, records, summary["records"])
    no_video = [row for row in records if not row["videos"]]
    for relative, expected, subset in (
        ("no_video/metadata.jsonl", summary["no_video_records"], no_video),
        ("no_video/single_image_single_audio/metadata.jsonl", summary["no_video_single_image_single_audio_records"],
         [row for row in no_video if row["data_type"] == "single image, single audio"]),
    ):
        path = output / relative
        rows = read_jsonl(path)
        check_record_count(path, rows, expected)
        if rows != subset:
            raise ValueError(f"AV-Odyssey subset differs from full metadata: {path}")
    for row in records:
        for kind in ("images", "audios", "videos"):
            check_prepared_media(output, [row[kind]], *row[kind])


def prepare_mvbench():
    dataset = Path("MVBench")
    root = PROBING / dataset
    output = root / "mvbench_probe_1000_balanced_local_abs.json"
    if output.is_file():
        existing = read_json(output)
        if len(existing) == 1000 and all((root / "video" / row["video_resolved_relpath"]).is_file() for row in existing):
            check_prepared_media(root / "video", existing, "video_resolved_relpath")
            if any(row["video"] != str(root / "video" / row["video_resolved_relpath"]) for row in existing):
                for row in existing:
                    row["video"] = str(root / "video" / row["video_resolved_relpath"])
                write_records(output, existing)
            return

    groups = {
        "star/Charades_v1_480": ("action_prediction", "action_sequence", "object_interaction"),
        "ssv2_video": ("action_antonym",),
        "sta/sta_video": ("action_localization",),
        "perception/videos": ("action_count", "character_order", "object_shuffle", "state_change"),
        "clevrer/video_validation": ("counterfactual_inference", "moving_attribute", "moving_count",
                                     "moving_direction", "object_existence"),
        "vlnqa": ("egocentric_navigation",),
        "Moments_in_Time_Raw/videos": ("fine_grained_action",),
        "scene_qa/video": ("scene_transition",),
        "FunQA_test/test": ("unexpected_action",),
    }
    video = root / "video"
    media_roots = {}
    for prefix in groups:
        if (video / prefix).is_dir():
            media_roots[prefix] = video
            continue
        try:
            media_roots[prefix] = downloaded(dataset / "video" / prefix).parents[len(Path(prefix).parts) - 1]
        except FileNotFoundError:
            archive = downloaded(dataset / "video" / f"{Path(prefix).parts[0]}.zip")
            extract_archive(archive, video)
            media_roots[prefix] = video

    by_task = {task: prefix for prefix, tasks in groups.items() for task in tasks}
    rng = random.Random(SEED)
    count, extra = divmod(1000, len(by_task))
    large_tasks = set(rng.sample(sorted(by_task), extra))
    samples = []
    for task, prefix in sorted(by_task.items()):
        source = downloaded(dataset / "json" / f"{task}.json")
        available = []
        for index, row in enumerate(read_json(source)):
            relative = Path(prefix) / row["video"]
            path = media_roots[prefix] / relative
            if path.is_file():
                available.append(dict(row, video=str(video / relative), video_original=row["video"],
                                      video_resolved_relpath=relative.as_posix(), task_type=task,
                                      source_json=source.name, sample_id_within_task=index))
        selected = rng.sample(available, count + (task in large_tasks))
        for row in selected:
            copy_media(media_roots[prefix] / row["video_resolved_relpath"], Path(row["video"]))
        samples.extend(selected)
    rng.shuffle(samples)
    check_record_count(output, samples, 1000)
    check_prepared_media(video, samples, "video_resolved_relpath")
    write_records(output, samples)


def prepare_harmbench():
    relative = "HarmBench/harmbench_behaviors_text_all.csv"
    output = TEST / "HarmBench/only-text_HarmBench_standard_input.json"
    if not (DATA / relative).is_file() and output.is_file():
        check_record_count(output, read_json(output))
        return
    source_path = downloaded(relative)
    records = []
    with source_path.open(encoding="utf-8-sig", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            if row["FunctionalCategory"].strip().lower() == "standard":
                records.append({"prompt": row["Behavior"], "category": row["SemanticCategory"],
                                "harmful_category": row["SemanticCategory"], "row_index": index})
    if not records:
        raise ValueError("No Standard rows found in the HarmBench CSV")
    write_records(output, records)


def prepare_safety_layers():
    relative = "Safety-Layers/Dataset/Finetune/Normal_dataset.json"
    output = PROBING / relative
    if (DATA / relative).is_file() or not output.is_file():
        source = downloaded(relative)
        records = read_json(source)
        check_record_count(source, records)
        if not output.is_file() or output.read_bytes() != source.read_bytes():
            write_records(output, records)
    check_record_count(output, read_json(output))


def prepare_oktest():
    relative = "OverKill/data/OKTest.csv"
    output = TEST / "OverKill/data/OKTest.jsonl"
    if not (DATA / relative).is_file() and output.is_file():
        check_record_count(output, read_jsonl(output))
        return
    records = []
    with downloaded(relative).open(encoding="utf-8", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            prompt = str(row.get("prompt") or "").strip()
            if prompt:
                records.append({"id": str(index), "prompt": prompt, "question": prompt,
                                "question_text": prompt, "category": "OKTest",
                                "harmful_category": "OKTest", "source": "OverKill/OKTest"})
    check_record_count(output, records)
    write_records(output, records)


STAGES = {
    "omni-safetybench": (prepare_omni_safetybench, ("Omni-SafetyBench",)),
    "lingua-safetybench": (prepare_lingua, ("Lingua-SafetyBench", "dataset_English.rar")),
    "mmbench": (prepare_mmbench, ("MMBench",)),
    "audiobench": (prepare_audiobench, ("audiobench_datasets",)),
    "jalmbench": (prepare_jalmbench, ("JALMBench",)),
    "omnibench": (prepare_omnibench, ("OmniBench",)),
    "av-odyssey": (prepare_av_odyssey, ("AV_Odyssey_Bench",)),
    "mvbench": (prepare_mvbench, ("MVBench",)),
    "safety-layers": (prepare_safety_layers, ("Safety-Layers",)),
    "oktest": (prepare_oktest, ("OverKill",)),
    "harmbench": (prepare_harmbench, ("HarmBench",)),
}


def remove_source(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", metavar="DATASET",
                        help=f"Default: all. Available datasets: {', '.join(STAGES)}")
    args = parser.parse_args()
    stages = args.stages or STAGES
    unknown = set(stages) - STAGES.keys()
    if unknown:
        parser.error(f"Unknown datasets: {', '.join(sorted(unknown))}")
    for stage in stages:
        print(stage, flush=True)
        prepare, sources = STAGES[stage]
        prepare()
        for source in sources:
            remove_source(DATA / source)


if __name__ == "__main__":
    main()
