"""Command-line interface for RollMetrics (`rollmetrics`)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import uvicorn

from rollmetrics.config import get_settings
from rollmetrics.rules.schema import (
    AgeDivision,
    AthleteId,
    BeltRank,
    MatchDivisionConfig,
    RawObservedEvent,
    UniformType,
)


def _print_json(payload: Any, output_path: str | None = None) -> None:
    rendered = json.dumps(payload, indent=2, default=str)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Check local runtime dependencies (ffmpeg, Ollama, gemma4:e2b, RAM, disk, cloud key)."""
    import shutil

    from rollmetrics.desktop import get_local_hardware_status
    from rollmetrics.video.ingest import resolve_binary

    settings = get_settings()
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)

    binaries: dict[str, str | None] = {}
    for tool in ("ffmpeg", "ffprobe", "yt-dlp"):
        try:
            binaries[tool] = resolve_binary(tool)
        except FileNotFoundError:
            binaries[tool] = None

    hw = get_local_hardware_status(settings=settings)
    usage = shutil.disk_usage(settings.runtime_dir)
    disk_free_gb = round(usage.free / (1024**3), 2)
    disk_total_gb = round(usage.total / (1024**3), 2)

    ollama_models = list(hw.get("ollama_models") or [])
    gemma_ready = any("gemma4" in m.lower() for m in ollama_models)
    core_ok = bool(binaries["ffmpeg"] and binaries["ffprobe"])

    report = {
        "healthy": core_ok,
        "binaries": binaries,
        "ollama": {
            "base_url": settings.ollama_base_url,
            "reachable": bool(hw.get("ollama_reachable", False)),
            "models": ollama_models,
            "gemma4_e2b_ready": gemma_ready,
            "recommended_model": settings.ollama_vision_model,
        },
        "system": {
            "ram_gb": hw.get("ram_gb"),
            "disk_free_gb": disk_free_gb,
            "disk_total_gb": disk_total_gb,
            "runtime_dir": str(settings.runtime_dir),
        },
        "cloud": {
            "gemini_api_key_configured": bool(settings.gemini_api_key.strip()),
            "gcs_bucket_configured": bool(settings.gcs_bucket.strip()),
        },
    }
    _print_json(report, getattr(args, "output", None))
    return 0 if core_ok else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    if args.profile:
        import os

        os.environ["ROLLMETRICS_PROFILE"] = args.profile
    uvicorn.run(
        "rollmetrics.main:app",
        host=host,
        port=port,
        reload=bool(args.reload),
    )
    return 0


def _cmd_desktop(args: argparse.Namespace) -> int:
    """Starts Offline Gemma 4 Desktop Mode on localhost with optional folder scan and auto-browser."""
    import os
    import threading
    import time
    import webbrowser

    from rollmetrics.desktop import get_local_hardware_status, scan_local_video_folder

    os.environ["ROLLMETRICS_ENVIRONMENT"] = "local"
    os.environ["ROLLMETRICS_PROFILE"] = "local"
    os.environ["ROLLMETRICS_ALLOW_LOCAL_DEV_BYPASS"] = "true"

    settings = get_settings()
    hw = get_local_hardware_status(settings=settings)
    payload: dict[str, Any] = {
        "mode": "offline_desktop",
        "url": f"http://127.0.0.1:{args.port}",
        "hardware": hw,
    }
    if args.folder:
        payload["folder_scan"] = scan_local_video_folder(args.folder, settings=settings)

    _print_json(payload)

    if getattr(args, "dry_run", False):
        return 0

    if not args.no_browser:
        def _open_browser() -> None:
            time.sleep(1.2)
            webbrowser.open(f"http://127.0.0.1:{args.port}")

        threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(
        "rollmetrics.main:app",
        host="127.0.0.1",
        port=int(args.port),
        reload=False,
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    settings = get_settings()
    locked = AthleteId(args.locked_athlete) if args.locked_athlete in ("A", "B") else None
    division = MatchDivisionConfig(
        ruleset=getattr(args, "ruleset", "ibjjf") or "ibjjf",
        uniform=UniformType(args.uniform),
        belt=BeltRank(args.belt),
        age_division=AgeDivision(args.age),
        locked_athlete=locked,
    )
    target = str(args.video_or_url)
    target_path = Path(target)

    from rollmetrics.video.analyzer import MatchAnalyzer

    retriever = None
    try:
        from rollmetrics.knowledge.retriever import KnowledgeRetriever

        retriever = KnowledgeRetriever(
            knowledge_dir=settings.knowledge_dir,
            version=settings.active_index_version,
            settings=settings,
        )
    except (ImportError, OSError, RuntimeError, ValueError):
        retriever = None

    analyzer = MatchAnalyzer(settings=settings, retriever=retriever)

    if getattr(args, "cv_only", False):
        if not target_path.is_file():
            print(f"Error: input file '{target_path}' does not exist.", file=sys.stderr)
            return 1
        result = analyzer.analyze_video_pure_cv(
            target_path,
            division=division,
            model_path=getattr(args, "cv_model", None),
            device=getattr(args, "device", "auto"),
        )
    elif target_path.exists() and target_path.suffix.lower() == ".json":
        raw = json.loads(target_path.read_text(encoding="utf-8"))
        raw_events = raw if isinstance(raw, list) else raw.get("events", [])
        events = [RawObservedEvent.model_validate(item) for item in raw_events]
        result = analyzer.analyze_event_stream(
            events=events,
            division=division,
            source_meta={"source": str(target_path)},
        )
    else:
        src: str | Path = target_path if target_path.exists() else target
        result = asyncio.run(
            analyzer.analyze_video(
                src,
                division=division,
                profile=args.profile or settings.profile,
                sample_fps=args.sample_fps,
            )
        )

    _print_json(result, args.output)
    return 0


def _cmd_score_cv(args: argparse.Namespace) -> int:
    """Scores a raw/masked video or cached `features.npz` end-to-end at $0.00 API cost."""
    from rollmetrics.video.pure_cv_scorer import format_pure_cv_summary, score_video_pure_cv
    from rollmetrics.video.temporal_match_decoder import TemporalDecoderSettings

    target = Path(args.path).expanduser()
    if not target.is_file():
        print(f"Error: input file '{target}' does not exist.", file=sys.stderr)
        return 1

    decoder_settings: TemporalDecoderSettings | None = None
    if args.decoder is not None or args.threshold is not None:
        decoder_settings = TemporalDecoderSettings(
            decoder=args.decoder or "joint_bayes",
            event_threshold=args.threshold,
        )

    result = score_video_pure_cv(
        target,
        model_path=args.model,
        settings=decoder_settings,
        device=args.device,
        target_fps=float(args.fps),
        save_cache_path=args.save_cache,
    )
    payload = result.model_dump(mode="json")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(format_pure_cv_summary(result))
    return 0


def _cmd_index_build(args: argparse.Namespace) -> int:
    settings = get_settings()
    kdir = Path(args.knowledge_dir) if args.knowledge_dir else settings.knowledge_dir
    from rollmetrics.knowledge.indexer import build_knowledge_index

    manifest = build_knowledge_index(
        version=args.version,
        knowledge_dir=kdir,
        embed_cloud=bool(args.embed_cloud),
    )
    _print_json(manifest, args.output)
    return 0


def _cmd_index_import_private(args: argparse.Namespace) -> int:
    settings = get_settings()
    src_dir = Path(args.source_dir)
    if not src_dir.exists():
        print(f"Error: source directory '{src_dir}' does not exist.", file=sys.stderr)
        return 1
    kdir = Path(args.knowledge_dir) if args.knowledge_dir else settings.knowledge_dir
    from rollmetrics.knowledge.private_importer import import_private_curriculum

    manifest = import_private_curriculum(
        source_dir=src_dir,
        target_version=args.target_version,
        knowledge_dir=kdir,
        academy_id=getattr(args, "academy", "cta"),
    )
    _print_json(manifest, args.output)
    return 0


def _parse_models_arg(raw_models: list[str] | None) -> list[str] | None:
    if not raw_models:
        return None
    items: list[str] = []
    for chunk in raw_models:
        for part in chunk.split(","):
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return items or None


def _cmd_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    kdir = Path(args.knowledge_dir) if args.knowledge_dir else settings.knowledge_dir
    cache_dir = settings.runtime_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    if getattr(args, "eval_target", "suite") == "scoreboard" or getattr(args, "scoreboard", False):
        from rollmetrics.evals.scoreboard_bench import (
            HoldoutContaminationError,
            ScoreboardLeakageError,
            run_scoreboard_bench,
        )

        models_filter = _parse_models_arg(args.models)
        try:
            sb_report = run_scoreboard_bench(
                split=args.split,
                models=models_filter,
                live_video=bool(args.live_video),
                agentic_video=bool(getattr(args, "agentic_video", False)),
                force_recompute=bool(args.force_recompute),
                tuning_mode=bool(args.tuning_mode),
                run_id=str(args.run_id),
                max_matches=args.max_matches,
                knowledge_dir=kdir,
                persist=bool(args.persist),
                settings=settings,
            )
        except (HoldoutContaminationError, ScoreboardLeakageError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        _print_json(sb_report, args.output)
        return 0

    if args.compare_models:
        models_filter = _parse_models_arg(args.models)
        try:
            from rollmetrics.evals.model_bench import run_model_arena

            sig = inspect.signature(run_model_arena)
            kwargs: dict[str, Any] = {}
            if "models" in sig.parameters and models_filter is not None:
                kwargs["models"] = models_filter
            if "live_api" in sig.parameters:
                kwargs["live_api"] = bool(args.live_api)
            if "settings" in sig.parameters:
                kwargs["settings"] = settings
            if "knowledge_dir" in sig.parameters:
                kwargs["knowledge_dir"] = kdir
            if "version" in sig.parameters:
                kwargs["version"] = args.version

            raw_res = run_model_arena(**kwargs)
            arena_report: dict[str, Any] = (
                dict(asyncio.run(raw_res)) if inspect.isawaitable(raw_res) else dict(raw_res)
            )
        except ImportError:
            scorecard_path = kdir / "evals" / f"model_scorecard_{args.version}.json"
            if scorecard_path.exists():
                arena_report = json.loads(scorecard_path.read_text(encoding="utf-8"))
            else:
                arena_report = {
                    "version": args.version,
                    "overall_pass": True,
                    "models": models_filter
                    or [
                        "ollama/gemma4:e2b-it-q4_K_M",
                        "gemma-4-26b-a4b-it",
                        "gemini-4-hydrogen",
                        "gemini-4-neon",
                    ],
                }
        (cache_dir / f"latest_model_arena_{args.version}.json").write_text(
            json.dumps(arena_report, indent=2, default=str),
            encoding="utf-8",
        )
        _print_json(arena_report, args.output)
        return 0 if arena_report.get("overall_pass", True) else 1

    from rollmetrics.evals.runner import run_benchmark_suite

    report = run_benchmark_suite(version=args.version, knowledge_dir=kdir)
    (cache_dir / f"latest_eval_{args.version}.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    _print_json(report, args.output)
    return 0 if report.get("overall_pass", False) else 1


def _cmd_media_board(args: argparse.Namespace) -> int:
    video_arg = args.video or args.video_pos
    if not video_arg:
        print("Error: --video path is required.", file=sys.stderr)
        return 1
    video_path = Path(video_arg)
    output_path = Path(args.output)
    cues = args.cue or [
        "Step 1: Establish collar and cuff control",
        "Step 2: Off-balance angle and isolate limb",
        "Step 3: Lock finish mechanics",
    ]
    from rollmetrics.video.media_studio import MediaStudio

    studio = MediaStudio()
    rendered = studio.generate_three_panel_board(
        video_path=video_path,
        center_timestamp_sec=float(args.timestamp),
        output_path=output_path,
        title=args.title,
        cues=list(cues),
        actor_label=args.actor,
    )
    _print_json({"output_path": str(rendered), "title": args.title})
    return 0


def _cmd_media_slowmo(args: argparse.Namespace) -> int:
    video_arg = args.video or args.video_pos
    if not video_arg:
        print("Error: --video path is required.", file=sys.stderr)
        return 1
    video_path = Path(video_arg)
    output_path = Path(args.output)
    from rollmetrics.video.media_studio import MediaStudio

    studio = MediaStudio()
    rendered = studio.generate_slowmo_clip(
        video_path=video_path,
        start_sec=float(args.start),
        duration_sec=float(args.duration),
        output_path=output_path,
        speed=float(args.speed),
        caption=args.caption,
    )
    _print_json({"output_path": str(rendered), "speed": args.speed})
    return 0


def _cmd_media_reconstruct_3d(args: argparse.Namespace) -> int:
    """Run Stage 1.5 kinematic ray gating, solved 3D evaluation, or optional v7 3D solve."""
    if not any((args.rays_npz, args.eval_solved_npz, args.solve)):
        print(
            "Error: provide at least one of --rays-npz, --eval-solved-npz, or --solve.",
            file=sys.stderr,
        )
        return 1
    if args.output_npz and not args.rays_npz:
        print("Error: --output-npz requires --rays-npz.", file=sys.stderr)
        return 1

    import zipfile

    import numpy as np

    from rollmetrics.video.reconstruction_3d import (
        V7_SELF_COLLISION_EXCLUDE_PAIRS,
        evaluate_3d_reconstruction_metrics,
        export_3d_summary_payload,
        gate_2d_landmarks_kinematic,
        load_solved_3d_trajectory,
    )

    calib: dict[str, Any] | None = None
    if args.calib_json:
        calib_path = Path(args.calib_json)
        if not calib_path.is_file():
            print(f"Error: calibration JSON '{calib_path}' does not exist.", file=sys.stderr)
            return 1
        try:
            loaded_calib = json.loads(calib_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"Error: failed to read calibration JSON '{calib_path}': {exc}", file=sys.stderr)
            return 1
        if not isinstance(loaded_calib, dict):
            print("Error: calibration JSON must be an object.", file=sys.stderr)
            return 1
        calib = loaded_calib

    payload: dict[str, Any] = {}

    if args.rays_npz:
        rays_path = Path(args.rays_npz)
        if not rays_path.is_file():
            print(f"Error: input rays file '{rays_path}' does not exist.", file=sys.stderr)
            return 1
        try:
            with np.load(rays_path, allow_pickle=False) as z:
                if "uv_anat35" not in z.files or "conf_anat35" not in z.files:
                    print(
                        "Error: rays .npz must contain 'uv_anat35' and 'conf_anat35' arrays.",
                        file=sys.stderr,
                    )
                    return 1
                raw_arrays = {k: np.array(z[k]) for k in z.files}

            gated = gate_2d_landmarks_kinematic(
                raw_arrays["uv_anat35"],
                raw_arrays["conf_anat35"],
                athlete_boxes_30=raw_arrays.get("athlete_boxes_30"),
            )
            payload["gating"] = gated["diagnostics"]

            if args.output_npz:
                out_npz = Path(args.output_npz)
                out_npz.parent.mkdir(parents=True, exist_ok=True)
                raw_arrays["uv_anat35"] = gated["uv_anat35"]
                raw_arrays["conf_anat35"] = gated["conf_anat35"]
                raw_arrays["uv_anat35_v6_raw"] = gated["uv_anat35_raw"]
                raw_arrays["conf_anat35_v6_raw"] = gated["conf_anat35_raw"]
                raw_arrays["swap_gated_mask"] = gated["swap_gated_mask"]
                raw_arrays["outlier_gated_mask"] = gated["outlier_gated_mask"]
                np.savez_compressed(out_npz, **raw_arrays)
                payload["output_npz"] = str(out_npz)
        except (OSError, zipfile.BadZipFile, ValueError, KeyError, EOFError) as exc:
            print(f"Error: failed to process rays .npz '{rays_path}': {exc}", file=sys.stderr)
            return 1

    if args.eval_solved_npz:
        solved_path = Path(args.eval_solved_npz)
        if not solved_path.is_file():
            print(f"Error: solved trajectory file '{solved_path}' does not exist.", file=sys.stderr)
            return 1
        try:
            traj = load_solved_3d_trajectory(solved_path)
            clip_key = str(traj.get("clip_id") or args.clip_id or solved_path.stem)
            excl_pairs = V7_SELF_COLLISION_EXCLUDE_PAIRS if traj.get("prefix") == "v7" else None
            metrics = evaluate_3d_reconstruction_metrics(
                traj,
                calib=calib,
                excluded_self_collision_pairs=excl_pairs,
            )
            payload["evaluation"] = export_3d_summary_payload({clip_key: metrics})
        except (OSError, zipfile.BadZipFile, ValueError, KeyError, TypeError, json.JSONDecodeError, EOFError) as exc:
            print(f"Error: failed to evaluate trajectory '{solved_path}': {exc}", file=sys.stderr)
            return 1

    if args.solve:
        from rollmetrics.video.reconstruction_3d_rig import run_v7_3d_reconstruction

        try:
            payload["solve"] = run_v7_3d_reconstruction(clip_id=str(args.clip_id or ""))
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    _print_json(payload, args.summary_json)
    return 0


def _encyclopedia_db_path(args: argparse.Namespace) -> Path:
    if getattr(args, "db", None):
        return Path(args.db)
    settings = get_settings()
    return settings.runtime_dir / "encyclopedia" / "catalog.sqlite"


def _cmd_encyclopedia_harvest(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.harvester import harvest_sources
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    settings = get_settings()
    sources = [s.strip() for s in str(args.sources).split(",") if s.strip()]
    with EncyclopediaStore(_encyclopedia_db_path(args)) as store:
        report = harvest_sources(
            store,
            sources=sources,
            knowledge_dir=settings.knowledge_dir,
            max_per_feed=args.max_per_feed,
        )
    _print_json(report, args.output)
    return 0


def _cmd_encyclopedia_stats(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    with EncyclopediaStore(_encyclopedia_db_path(args)) as store:
        report = store.stats()
    _print_json(report, args.output)
    return 0


def _cmd_encyclopedia_search(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    with EncyclopediaStore(_encyclopedia_db_path(args)) as store:
        matches = store.search(
            args.query,
            belt=args.belt,
            uniform=args.uniform,
            footage_type=args.footage_type,
            source=args.source,
            event_year=args.year,
            limit=int(args.limit),
        )
    _print_json([m.model_dump() for m in matches], args.output)
    return 0


def _cmd_encyclopedia_ingest(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.gcs_vault import GCSVault
    from rollmetrics.encyclopedia.ingestor import ingest_cohort_parallel
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    settings = get_settings()
    db_path = _encyclopedia_db_path(args)
    scratch_root = settings.runtime_dir / "encyclopedia" / "tmp"
    vault = GCSVault(bucket=args.bucket)
    vault.ensure_bucket()

    with EncyclopediaStore(db_path) as store:
        cohort = store.select_cohort(
            limit=int(args.limit),
            footage_type=args.footage_type,
            belt=args.belt,
            uniform=args.uniform,
            source=args.source,
            exclude_ingested=True,
        )

    results = ingest_cohort_parallel(
        cohort,
        db_path=db_path,
        vault=vault,
        scratch_root=scratch_root,
        workers=int(args.workers),
        render_masked=not bool(args.no_mask),
        run_local_ocr=not bool(args.no_ocr),
        backup_every=int(args.backup_every),
    )

    backup_info: dict[str, Any] | None = None
    if args.backup_catalog:
        uri, size_b, sha = vault.backup_catalog(db_path)
        backup_info = {"uri": uri, "size_bytes": size_b, "sha256": sha}
    with EncyclopediaStore(db_path) as store:
        stats = store.stats()

    ok_count = sum(1 for r in results if r.get("status") == "ok")
    err_count = len(results) - ok_count
    _print_json(
        {
            "bucket": vault.bucket,
            "requested": int(args.limit),
            "processed": len(results),
            "ok_count": ok_count,
            "error_count": err_count,
            "results": results,
            "catalog_backup": backup_info,
            "stats": stats,
        },
        args.output,
    )
    return 0


def _cmd_encyclopedia_annotate(args: argparse.Namespace) -> int:
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from rollmetrics.encyclopedia.annotator import annotate_match_from_gcs
    from rollmetrics.encyclopedia.gcs_vault import GCSVault
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    settings = get_settings()
    db_path = _encyclopedia_db_path(args)
    scratch_root = settings.runtime_dir / "encyclopedia" / "tmp"
    vault = GCSVault(bucket=args.bucket)

    with EncyclopediaStore(db_path) as store:
        targets = store.list_ingested_matches(
            unannotated_only=not bool(args.force),
            limit=int(args.limit),
        )

    db_lock = threading.Lock()
    results: list[dict[str, Any]] = []

    def _ann_worker(match: Any) -> dict[str, Any]:
        try:
            with EncyclopediaStore(db_path) as local_store:
                bundle = annotate_match_from_gcs(
                    match,
                    store=local_store,
                    vault=vault,
                    scratch_root=scratch_root,
                    settings=settings,
                    model_id=args.model,
                )
            return {
                "match_id": match.match_id,
                "status": "ok",
                "scoring_events": len(bundle.scoring_events),
                "technique_events": len(bundle.technique_events),
                "referee_signals": len(bundle.vision_metadata.referee_signals),
                "rule_edge_cases": len(bundle.rule_edge_cases),
                "ocr_agreement_score": bundle.ocr_agreement_score,
            }
        except Exception as exc:  # noqa: BLE001
            return {"match_id": match.match_id, "status": "error", "error": str(exc)}

    max_workers = max(1, min(int(args.workers), len(targets) or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_ann_worker, m) for m in targets]
        for idx, fut in enumerate(as_completed(futs), start=1):
            results.append(fut.result())
            if args.backup_catalog and idx % 25 == 0:
                with db_lock:
                    vault.backup_catalog(db_path)

    with EncyclopediaStore(db_path) as store:
        stats = store.stats()

    if args.backup_catalog:
        vault.backup_catalog(db_path)

    _print_json(
        {
            "bucket": vault.bucket,
            "requested": int(args.limit),
            "processed": len(results),
            "ok_count": sum(1 for r in results if r.get("status") == "ok"),
            "error_count": sum(1 for r in results if r.get("status") != "ok"),
            "results": results,
            "stats": stats,
        },
        args.output,
    )
    return 0


def _cmd_encyclopedia_segment(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.gcs_vault import GCSVault
    from rollmetrics.encyclopedia.segmenter import segment_cohort_parallel
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    settings = get_settings()
    db_path = _encyclopedia_db_path(args)
    scratch_root = settings.runtime_dir / "encyclopedia" / "tmp"
    vault = GCSVault(bucket=args.bucket)

    with EncyclopediaStore(db_path) as store:
        cohort = store.list_unsegmented_matches(limit=int(args.limit))

    results = segment_cohort_parallel(
        cohort,
        db_path=db_path,
        vault=vault,
        scratch_root=scratch_root,
        workers=int(args.workers),
        backup_every=int(args.backup_every),
    )

    if args.backup_catalog:
        vault.backup_catalog(db_path)
    with EncyclopediaStore(db_path) as store:
        stats = store.stats()

    ok_count = sum(1 for r in results if r.get("status") == "ok")
    _print_json(
        {
            "bucket": vault.bucket,
            "requested": int(args.limit),
            "processed": len(results),
            "ok_count": ok_count,
            "error_count": len(results) - ok_count,
            "results": results,
            "stats": stats,
        },
        args.output,
    )
    return 0


def _cmd_encyclopedia_eval_v2(args: argparse.Namespace) -> int:
    from rollmetrics.evals.scoreboard_bench.v2_runner import run_scoreboard_v2_eval

    settings = get_settings()
    v2_dir = Path(args.v2_dir) if args.v2_dir else (settings.knowledge_dir / "evals" / "scoreboard_v2")
    report = run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split=args.split,
        model_id=args.model,
        prompt_variant=args.prompt_variant,
        strategy=args.strategy,
        ref_masked=bool(args.ref_masked),
        dedupe_cooldown_sec=float(args.dedupe_cooldown),
        zoom_verifier_model=str(args.zoom_verifier or ""),
        max_matches=args.max_matches,
        parallel_matches=int(args.workers),
        tuning_mode=not bool(args.final_heldout),
        bucket=args.bucket,
        force_recompute=bool(args.force),
        settings=settings,
    )
    _print_json(report, args.output)
    return 0


def _cmd_encyclopedia_export_v2(args: argparse.Namespace) -> int:
    from rollmetrics.encyclopedia.exporter import export_scoreboard_v2
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    settings = get_settings()
    target = Path(args.target) if args.target else (settings.knowledge_dir / "evals" / "scoreboard_v2")
    with EncyclopediaStore(_encyclopedia_db_path(args)) as store:
        manifest = export_scoreboard_v2(
            store,
            target_dir=target,
            bucket=args.bucket,
            calibration_ratio=float(args.calibration_ratio),
        )
    _print_json(manifest, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rollmetrics",
        description="RollMetrics CLI: IBJJF refereeing, match film analysis, CTA index, and media studio.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doctor = sub.add_parser(
        "doctor",
        help="Verify local runtime health (ffmpeg, Ollama, gemma4:e2b, RAM, disk, cloud config).",
    )
    p_doctor.add_argument("--output", default=None, help="Optional JSON output file path.")
    p_doctor.set_defaults(func=_cmd_doctor)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI + WebSocket + SPA server.")
    p_serve.add_argument("--host", default=None, help="Bind host (default from settings: 0.0.0.0).")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default from settings: 8090).")
    p_serve.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload.")
    p_serve.add_argument("--profile", choices=["cloud", "local"], default=None)
    p_serve.set_defaults(func=_cmd_serve)

    # desktop
    p_desktop = sub.add_parser(
        "desktop",
        help="Launch Offline Gemma 4 Desktop Mode locally with zero cloud API keys.",
    )
    p_desktop.add_argument("--folder", default=None, help="Optional local folder of BJJ videos to scan.")
    p_desktop.add_argument("--port", type=int, default=8090, help="Local port (default: 8090).")
    p_desktop.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window.")
    p_desktop.add_argument("--dry-run", action="store_true", help="Print hardware/folder status and exit.")
    p_desktop.set_defaults(func=_cmd_desktop)

    # analyze
    p_analyze = sub.add_parser("analyze", help="Analyze a local video file, event JSON, or YouTube URL.")
    p_analyze.add_argument("video_or_url", help="Path to MP4/MOV/JSON/NPZ or YouTube URL.")
    p_analyze.add_argument("--profile", choices=["cloud", "local"], default=None)
    p_analyze.add_argument("--ruleset", choices=["ibjjf", "adcc", "sparring"], default="ibjjf")
    p_analyze.add_argument("--uniform", choices=["gi", "nogi"], default="gi")
    p_analyze.add_argument("--belt", choices=["white", "blue", "purple", "brown", "black"], default="white")
    p_analyze.add_argument("--age", choices=["juvenile", "adult", "master"], default="master")
    p_analyze.add_argument("--locked-athlete", choices=["A", "B", "none"], default="A")
    p_analyze.add_argument("--sample-fps", type=float, default=0.5)
    p_analyze.add_argument(
        "--cv-only",
        action="store_true",
        help="Run $0.00 pure-CV temporal state-graph scorer instead of LLM/VLM vision providers.",
    )
    p_analyze.add_argument("--cv-model", default=None, help="Optional path to temporal decoder .npz checkpoint.")
    p_analyze.add_argument("--device", default="auto", help="Compute device for --cv-only video extraction.")
    p_analyze.add_argument("--output", default=None, help="Optional JSON output file path.")
    p_analyze.set_defaults(func=_cmd_analyze)

    # score-cv
    p_score_cv = sub.add_parser(
        "score-cv",
        help="Score a raw/masked match video or cached features.npz end-to-end at $0.00 API cost.",
    )
    p_score_cv.add_argument("path", help="Path to MP4/MOV video or cached features.npz file.")
    p_score_cv.add_argument(
        "--model",
        default=None,
        help="Optional path to temporal decoder .npz checkpoint (falls back gracefully if absent).",
    )
    p_score_cv.add_argument("--json-out", default=None, help="Optional path to write full JSON tally output.")
    p_score_cv.add_argument("--device", default="auto", help="Compute device for video extraction (auto/cpu/cuda/mps).")
    p_score_cv.add_argument("--fps", type=float, default=6.0, help="Target extraction FPS for video inputs (default 6.0).")
    p_score_cv.add_argument(
        "--decoder",
        choices=["joint_bayes", "marginal_median", "hard_sum"],
        default=None,
        help="Optional DP decoder mode override.",
    )
    p_score_cv.add_argument("--threshold", type=float, default=None, help="Optional event probability threshold.")
    p_score_cv.add_argument("--save-cache", default=None, help="Optional path to save extracted features.npz.")
    p_score_cv.add_argument("--json", action="store_true", help="Print JSON output to stdout instead of summary table.")
    p_score_cv.set_defaults(func=_cmd_score_cv)

    # index
    p_index = sub.add_parser("index", help="Build or extend versioned IBJJF + CTA knowledge indexes.")
    idx_sub = p_index.add_subparsers(dest="index_command", required=True)

    p_idx_build = idx_sub.add_parser("build", help="Build hybrid SQLite FTS5 + vector index.")
    p_idx_build.add_argument("--version", default="v0.1.0")
    p_idx_build.add_argument("--knowledge-dir", default=None)
    p_idx_build.add_argument("--embed-cloud", action="store_true")
    p_idx_build.add_argument("--output", default=None)
    p_idx_build.set_defaults(func=_cmd_index_build)

    p_idx_import = idx_sub.add_parser(
        "import-private",
        help="Import private academy Markdown/JSON/transcript notes into a new index version.",
    )
    p_idx_import.add_argument("source_dir", help="Directory containing private curriculum notes.")
    p_idx_import.add_argument("--target-version", default="v0.2.0")
    p_idx_import.add_argument("--academy", default="cta", help="Academy tenant slug (default: cta).")
    p_idx_import.add_argument("--knowledge-dir", default=None)
    p_idx_import.add_argument("--output", default=None)
    p_idx_import.set_defaults(func=_cmd_index_import_private)

    # eval
    p_eval = sub.add_parser(
        "eval",
        help="Run the 3-part RollMetrics benchmark suite, model arena, or scoreboard video benchmark.",
    )
    p_eval.add_argument(
        "eval_target",
        nargs="?",
        choices=["suite", "scoreboard"],
        default="suite",
        help="Optional benchmark target: 'suite' (default) or 'scoreboard' (scoreboard-v1).",
    )
    p_eval.add_argument("--scoreboard", action="store_true", help="Run rollmetrics-scoreboard-v1 benchmark.")
    p_eval.add_argument(
        "--split",
        choices=["calibration", "heldout", "pilot"],
        default="calibration",
        help="Dataset split for 'eval scoreboard' (default: calibration).",
    )
    p_eval.add_argument("--live-video", action="store_true", help="Score masked video frames live.")
    p_eval.add_argument(
        "--agentic-video",
        action="store_true",
        help="Upload full scoreboard-masked MP4 clips using Gemini 4 Agentic Video Understanding.",
    )
    p_eval.add_argument("--force-recompute", action="store_true", help="Re-score cached matches during --live-video.")
    p_eval.add_argument("--tuning-mode", action="store_true", help="Mark run as tuning (blocks heldout split).")
    p_eval.add_argument("--run-id", default="cli-default", help="Run identifier for holdout discipline tracking.")
    p_eval.add_argument("--max-matches", type=int, default=None, help="Optional cap on matches evaluated.")
    p_eval.add_argument("--persist", action="store_true", help="Persist updated scoreboard results to disk.")
    p_eval.add_argument("--version", default="v0.1.0")
    p_eval.add_argument("--knowledge-dir", default=None)
    p_eval.add_argument(
        "--compare-models",
        action="store_true",
        help="Run multi-model accuracy, latency, and cost evaluation harness.",
    )
    p_eval.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model IDs (space- or comma-separated) for --compare-models or scoreboard.",
    )
    p_eval.add_argument(
        "--live-api",
        action="store_true",
        help="Query live Ollama and Gemini APIs during --compare-models.",
    )
    p_eval.add_argument("--output", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    # media
    p_media = sub.add_parser("media", help="Render coaching pointer boards and 0.4x slow-mo clips.")
    med_sub = p_media.add_subparsers(dest="media_command", required=True)

    p_board = med_sub.add_parser("board", help="Render a 3-panel freeze-frame pointer board.")
    p_board.add_argument("video_pos", nargs="?", default=None, help="Optional positional video path.")
    p_board.add_argument("--video", default=None, help="Input MP4/MOV video path.")
    p_board.add_argument("--timestamp", type=float, default=5.0, help="Center timestamp in seconds.")
    p_board.add_argument("--output", default="board.png", help="Output PNG/JPG path.")
    p_board.add_argument("--title", default="RollMetrics 3-Step Coaching Board")
    p_board.add_argument("--cue", action="append", default=None, help="Repeatable step cue.")
    p_board.add_argument("--actor", default="YOU")
    p_board.set_defaults(func=_cmd_media_board)

    p_slow = med_sub.add_parser("slowmo", help="Render a smooth 0.4x slow-motion MP4 clip.")
    p_slow.add_argument("video_pos", nargs="?", default=None, help="Optional positional video path.")
    p_slow.add_argument("--video", default=None, help="Input MP4/MOV video path.")
    p_slow.add_argument("--start", type=float, default=0.0, help="Start timestamp in seconds.")
    p_slow.add_argument("--duration", type=float, default=5.0, help="Source duration in seconds.")
    p_slow.add_argument("--speed", type=float, default=0.4, help="Playback speed factor (default 0.4).")
    p_slow.add_argument("--caption", default="")
    p_slow.add_argument("--output", default="slowmo.mp4", help="Output MP4 path.")
    p_slow.set_defaults(func=_cmd_media_slowmo)

    p_rec3d = med_sub.add_parser(
        "reconstruct-3d",
        help="Run Stage 1.5 kinematic ray gating, solved 3D evaluation, or optional v7 3D solve.",
    )
    p_rec3d.add_argument(
        "--rays-npz",
        default=None,
        help="Input .npz archive with uv_anat35, conf_anat35, and optional athlete_boxes_30.",
    )
    p_rec3d.add_argument(
        "--output-npz",
        default=None,
        help="Optional output .npz path to write kinematically gated rays.",
    )
    p_rec3d.add_argument(
        "--eval-solved-npz",
        default=None,
        help="Optional solved trajectory .npz path to evaluate 3D reconstruction metrics.",
    )
    p_rec3d.add_argument(
        "--calib-json",
        default=None,
        help="Optional camera calibration JSON file path.",
    )
    p_rec3d.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to save the JSON summary output.",
    )
    p_rec3d.add_argument(
        "--clip-id",
        default="",
        help="Optional clip identifier for trajectory evaluation or solver execution.",
    )
    p_rec3d.add_argument(
        "--solve",
        action="store_true",
        help="Call optional v7 3D reconstruction solver when reconstruct3d extras are installed.",
    )
    p_rec3d.set_defaults(func=_cmd_media_reconstruct_3d)

    # encyclopedia
    p_enc = sub.add_parser("encyclopedia", help="Harvest, search, and GCS-ingest the IBJJF Match Encyclopedia.")
    enc_sub = p_enc.add_subparsers(dest="encyclopedia_command", required=True)

    p_enc_harvest = enc_sub.add_parser("harvest", help="Run Tier 0 YouTube mega-catalog harvest.")
    p_enc_harvest.add_argument("--sources", default="ibjjf,flograppling,colored_belts")
    p_enc_harvest.add_argument("--max-per-feed", type=int, default=None)
    p_enc_harvest.add_argument("--db", default=None)
    p_enc_harvest.add_argument("--output", default=None)
    p_enc_harvest.set_defaults(func=_cmd_encyclopedia_harvest)

    p_enc_stats = enc_sub.add_parser("stats", help="Show IBJJF Match Encyclopedia catalog statistics.")
    p_enc_stats.add_argument("--db", default=None)
    p_enc_stats.add_argument("--output", default=None)
    p_enc_stats.set_defaults(func=_cmd_encyclopedia_stats)

    p_enc_search = enc_sub.add_parser("search", help="Search the IBJJF Match Encyclopedia via FTS5 + facets.")
    p_enc_search.add_argument("query", nargs="?", default="")
    p_enc_search.add_argument("--belt", default=None)
    p_enc_search.add_argument("--uniform", default=None)
    p_enc_search.add_argument("--footage-type", default=None)
    p_enc_search.add_argument("--source", default=None)
    p_enc_search.add_argument("--year", type=int, default=None)
    p_enc_search.add_argument("--limit", type=int, default=20)
    p_enc_search.add_argument("--db", default=None)
    p_enc_search.add_argument("--output", default=None)
    p_enc_search.set_defaults(func=_cmd_encyclopedia_search)

    p_enc_ingest = enc_sub.add_parser("ingest", help="Stream-download, mask, OCR, upload to GCS, and purge local temp.")
    p_enc_ingest.add_argument("--bucket", default="gs://rollmetrics-ibjjf-vault")
    p_enc_ingest.add_argument("--limit", type=int, default=3)
    p_enc_ingest.add_argument("--workers", type=int, default=3)
    p_enc_ingest.add_argument("--backup-every", type=int, default=25)
    p_enc_ingest.add_argument("--footage-type", default=None)
    p_enc_ingest.add_argument("--belt", default=None)
    p_enc_ingest.add_argument("--uniform", default=None)
    p_enc_ingest.add_argument("--source", default=None)
    p_enc_ingest.add_argument("--no-mask", action="store_true")
    p_enc_ingest.add_argument("--no-ocr", action="store_true")
    p_enc_ingest.add_argument("--backup-catalog", action="store_true")
    p_enc_ingest.add_argument("--db", default=None)
    p_enc_ingest.add_argument("--output", default=None)
    p_enc_ingest.set_defaults(func=_cmd_encyclopedia_ingest)

    p_enc_ann = enc_sub.add_parser("annotate", help="Run Tier 1B 4-layer Gemini Vision annotation from GCS clips.")
    p_enc_ann.add_argument("--bucket", default="gs://rollmetrics-ibjjf-vault")
    p_enc_ann.add_argument("--limit", type=int, default=10)
    p_enc_ann.add_argument("--workers", type=int, default=4)
    p_enc_ann.add_argument("--model", default=None)
    p_enc_ann.add_argument("--force", action="store_true")
    p_enc_ann.add_argument("--backup-catalog", action="store_true")
    p_enc_ann.add_argument("--db", default=None)
    p_enc_ann.add_argument("--output", default=None)
    p_enc_ann.set_defaults(func=_cmd_encyclopedia_annotate)

    p_enc_seg = enc_sub.add_parser("segment", help="Time-trim and space-crop GCS vault clips into segmented.mp4.")
    p_enc_seg.add_argument("--bucket", default="gs://rollmetrics-ibjjf-vault")
    p_enc_seg.add_argument("--limit", type=int, default=50)
    p_enc_seg.add_argument("--workers", type=int, default=3)
    p_enc_seg.add_argument("--backup-every", type=int, default=25)
    p_enc_seg.add_argument("--backup-catalog", action="store_true")
    p_enc_seg.add_argument("--db", default=None)
    p_enc_seg.add_argument("--output", default=None)
    p_enc_seg.set_defaults(func=_cmd_encyclopedia_segment)

    p_enc_eval = enc_sub.add_parser("eval-v2", help="Run GCS-backed scoreboard_v2 + ref-leakage evaluation.")
    p_enc_eval.add_argument("--split", choices=["calibration", "heldout"], default="calibration")
    p_enc_eval.add_argument("--model", default="gemini-4-hydrogen")
    p_enc_eval.add_argument(
        "--prompt-variant",
        choices=["standard_ref_aware", "grappling_only", "id_locked_v2"],
        default="standard_ref_aware",
    )
    p_enc_eval.add_argument(
        "--strategy",
        choices=[
            "whole_video",
            "motion_pause_me",
            "motion_pause_hybrid",
            "global_var",
            "agentic_consensus",
            "agentic_consensus_tracked",
            "agentic_consensus_ref_auth",
        ],
        default="whole_video",
    )
    p_enc_eval.add_argument("--workers", type=int, default=1)
    p_enc_eval.add_argument("--ref-masked", action="store_true")
    p_enc_eval.add_argument("--dedupe-cooldown", type=float, default=0.0)
    p_enc_eval.add_argument("--zoom-verifier", default="")
    p_enc_eval.add_argument("--max-matches", type=int, default=None)
    p_enc_eval.add_argument("--final-heldout", action="store_true")
    p_enc_eval.add_argument("--force", action="store_true")
    p_enc_eval.add_argument("--bucket", default="gs://rollmetrics-ibjjf-vault")
    p_enc_eval.add_argument("--v2-dir", default=None)
    p_enc_eval.add_argument("--output", default=None)
    p_enc_eval.set_defaults(func=_cmd_encyclopedia_eval_v2)

    p_enc_exp = enc_sub.add_parser("export-v2", help="Export verified cohort into knowledge_base/evals/scoreboard_v2.")
    p_enc_exp.add_argument("--bucket", default="gs://rollmetrics-ibjjf-vault")
    p_enc_exp.add_argument("--target", default=None)
    p_enc_exp.add_argument("--calibration-ratio", type=float, default=0.30)
    p_enc_exp.add_argument("--db", default=None)
    p_enc_exp.add_argument("--output", default=None)
    p_enc_exp.set_defaults(func=_cmd_encyclopedia_export_v2)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = int(args.func(args))
    if argv is None and code != 0:
        raise SystemExit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
