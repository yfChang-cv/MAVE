"""People of one shot as tracked 3D bodies, in the camera of every frame.

Two models do all the work that v2 spread over a detector, a tracker, a pose
model and a dozen rules:

- SAM 3 (video) finds every "person" and follows each one through the shot
  with one id and a pixel mask per frame;
- SAM 3D Body turns each mask into a full-body mesh with 70 keypoints in
  metric camera space, legs included when they are out of frame or hidden.

Both stream frame by frame, so nothing per-pixel is kept for the whole shot
except small masks at the DA3 keyframes (for depth) and a coarse copy of every
mask (for the evaluation).
"""

from __future__ import annotations

import contextlib
import io
import os
import queue
import threading
import sys

import numpy as np

# Paths come from env.sh (or the environment); no machine-local defaults here.
SAM3_MODEL = os.environ.get("SAM3_MODEL", "")
BODY_SRC = os.environ.get("BODY_SRC", "")
BODY_MODEL = os.environ.get("BODY_MODEL", "")
DINOV3_SRC = os.environ.get("DINOV3_SRC", "")

# Masks kept for the evaluation, at this width.
EVAL_WIDTH = 320
# Below this share of the frame a mask is too small to fit a body to.
MIN_AREA = 0.0015

# MHR70 keypoints the doll follows, in this order: COCO 17, then big toes and neck.
DOLL_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14, 15, 18, 69]
FEET = [13, 14, 15, 16, 17, 18, 19, 20]  # ankles, toes, heels

_MODELS: dict[str, object] = {}


def sam3():
    if "sam3" not in _MODELS:
        import torch
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        model = Sam3VideoModel.from_pretrained(SAM3_MODEL).to("cuda", dtype=torch.bfloat16).eval()
        _MODELS["sam3"] = (Sam3VideoProcessor.from_pretrained(SAM3_MODEL), model, torch)
    return _MODELS["sam3"]


def body():
    if "body" not in _MODELS:
        import torch

        # The checkpoint builds its DINOv3 backbone through torch.hub from
        # GitHub, which the hub API refuses here; build it from a local clone.
        load = torch.hub.load

        def local_hub(repo, name, *args, **kwargs):
            if repo != "facebookresearch/dinov3":
                return load(repo, name, *args, **kwargs)
            if DINOV3_SRC not in sys.path:
                sys.path.insert(0, DINOV3_SRC)
            from dinov3.hub import backbones

            kwargs.pop("source", None)
            return getattr(backbones, name)(**kwargs)

        torch.hub.load = local_hub
        if BODY_SRC not in sys.path:
            sys.path.insert(0, BODY_SRC)
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

        with contextlib.redirect_stdout(io.StringIO()):
            net, cfg = load_sam_3d_body(f"{BODY_MODEL}/model.ckpt", mhr_path=f"{BODY_MODEL}/assets/mhr_model.pt")
            estimator = SAM3DBodyEstimator(net, cfg)
        _MODELS["body"] = (estimator, torch)
    return _MODELS["body"]


def surface_depth(vertices: np.ndarray, K: np.ndarray, mask: np.ndarray) -> float | None:
    """Depth of the body's visible surface: near vertices that land in the mask."""
    height, width = mask.shape
    z = vertices[:, 2]
    u = np.round(vertices[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(vertices[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    inside = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    inside[inside] = mask[v[inside], u[inside]]
    if inside.sum() < 50:
        return None
    # The front half of the body faces the camera; its middle is the surface depth.
    return float(np.percentile(z[inside], 25))


def main_regions(mask: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mask's connected regions holding at least a tenth of the largest one, and their box."""
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask, box
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    keep = np.isin(labels, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    ys, xs = np.nonzero(keep)
    return keep, np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=box.dtype)


def track_bodies_serial(frames: np.ndarray, Ks: np.ndarray, keyframes: list[int], key_size: tuple[int, int]) -> dict[int, dict]:
    """{track id: per-frame bodies} for one shot (frozen fuse_v3 code: one frame at a time).

    frames: (N, H, W, 3) RGB. Ks: (N, 3, 3) intrinsics at frame resolution,
    one per frame, so the bodies come out in the same camera as the scene.
    keyframes: frames where DA3 depth exists; key_size: its (height, width).

    Per track: "frames" (indices), "keypoints" (len x 70 x 3 camera metres),
    "doll" (len x 20 x 3), "surface" ({frame: visible-surface depth}),
    "key_masks" ({frame: bool mask at key_size}), "eval" ({frame: packed mask}),
    "boxes", "scores".
    """
    import cv2

    processor, model, torch = sam3()
    estimator, _ = body()
    count, height, width = frames.shape[:3]
    eval_size = (EVAL_WIDTH, int(round(height * EVAL_WIDTH / width)))
    keyset = set(keyframes)
    session = processor.init_video_session(
        video=list(frames), inference_device="cuda", video_storage_device="cpu", processing_device="cpu", dtype=torch.bfloat16
    )
    session = processor.add_text_prompt(session, "person")
    tracks: dict[int, dict] = {}
    for output in model.propagate_in_video_iterator(session):
        frame = output.frame_idx
        result = processor.postprocess_outputs(session, output)
        ids = result["object_ids"].tolist()
        if not ids:
            continue
        masks = result["masks"].cpu().numpy()
        boxes = result["boxes"].float().cpu().numpy()
        scores = result["scores"].float().cpu().numpy()
        # A few stray pixels far from the person stretch SAM 3's box over someone else,
        # and the body model then returns that other person: keep each mask's main
        # regions and box them again.
        for i in range(len(ids)):
            masks[i], boxes[i] = main_regions(masks[i], boxes[i])
        areas = masks.reshape(len(ids), -1).mean(axis=1)
        keep = [i for i in range(len(ids)) if areas[i] >= MIN_AREA]
        if not keep:
            continue
        K = torch.tensor(Ks[frame][None], dtype=torch.float32)
        with contextlib.redirect_stdout(io.StringIO()):
            outs = estimator.process_one_image(
                frames[frame], bboxes=boxes[keep], masks=masks[keep], cam_int=K, inference_type="body"
            )
        for i, out in zip(keep, outs):
            track = tracks.setdefault(
                ids[i], {"frames": [], "keypoints": [], "surface": {}, "key_masks": {}, "eval": {}, "boxes": [], "scores": []}
            )
            points = out["pred_keypoints_3d"] + out["pred_cam_t"]
            track["frames"].append(frame)
            track["keypoints"].append(points.astype(np.float32))
            track["boxes"].append(boxes[i])
            track["scores"].append(float(scores[i]))
            small = cv2.resize(masks[i].astype(np.uint8), eval_size, interpolation=cv2.INTER_NEAREST).astype(bool)
            track["eval"][frame] = np.packbits(small)
            if frame in keyset:
                depth = surface_depth(out["pred_vertices"] + out["pred_cam_t"], Ks[frame], masks[i])
                if depth is not None:
                    track["surface"][frame] = depth
                key_h, key_w = key_size
                track["key_masks"][frame] = cv2.resize(masks[i].astype(np.uint8), (key_w, key_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    for track in tracks.values():
        order = np.argsort(track["frames"])
        track["frames"] = np.asarray(track["frames"])[order]
        track["keypoints"] = np.stack(track["keypoints"])[order]
        track["boxes"] = np.stack(track["boxes"])[order]
        track["scores"] = np.asarray(track["scores"])[order]
    session = None
    torch.cuda.empty_cache()
    return tracks


CROPS = int(os.environ.get("BODY_CROPS", "24"))  # people crops per SAM 3D Body call (frames x most people, padded)


def body_frames(estimator, torch, items):
    """SAM 3D Body on several frames in one forward: items = [(image, boxes, masks, K)]; per item, its people's outputs.

    Same inputs per person as estimator.process_one_image(image, bboxes, masks, cam_int=K, inference_type="body"):
    each frame's crops, masks and intrinsics; frames padded to the same number of people (padding outputs dropped)."""
    from sam_3d_body.data.utils.prepare_batch import prepare_batch
    from sam_3d_body.utils import recursive_to

    batches = []
    for image, boxes, masks, K in items:
        height, width = image.shape[:2]
        masks = masks.reshape(-1, height, width, 1).astype(np.uint8)
        batch = prepare_batch(image, estimator.transform, boxes.reshape(-1, 4), masks, np.ones(len(masks), dtype=np.float32))
        batch["cam_int"] = K.to(batch["img"])
        batches.append(batch)
    most = max(b["img"].shape[1] for b in batches)
    keys = ["img", "img_size", "ori_img_size", "bbox_center", "bbox_scale", "bbox", "affine_trans", "mask", "mask_score", "person_valid"]
    merged = {}
    for key in keys:
        parts = []
        for b in batches:
            x = b[key]
            if x.shape[1] < most:  # pad with copies of the last person, marked not valid
                pad = x[:, -1:].expand(-1, most - x.shape[1], *x.shape[2:])
                x = torch.cat([x, torch.zeros_like(pad) if key == "person_valid" else pad], dim=1)
            parts.append(x)
        merged[key] = torch.cat(parts, dim=0)
    merged["cam_int"] = torch.cat([b["cam_int"] for b in batches], dim=0)
    merged["img_ori"] = [b["img_ori"][0] for b in batches]
    merged = recursive_to(merged, "cuda")
    with torch.no_grad():  # as process_one_image
        estimator.model._initialize_batch(merged)
        out = estimator.model.run_inference(items[0][0], merged, inference_type="body")["mhr"]
    out = recursive_to(recursive_to({k: out[k] for k in ("pred_keypoints_3d", "pred_vertices", "pred_cam_t")}, "cpu"), "numpy")
    return [[{k: out[k][f * most + i] for k in out} for i in range(b["img"].shape[1])] for f, b in enumerate(batches)]


def track_bodies(frames: np.ndarray, Ks: np.ndarray, keyframes: list[int], key_size: tuple[int, int]) -> dict[int, dict]:
    """track_bodies_serial's result, faster (release data preparation, 2026-10-30): SAM 3 runs on its own thread and CUDA
    stream while SAM 3D Body works on the frames already tracked, several frames per call. Same inputs per frame and
    person; on R089 the track ids, boxes and masks are identical and keypoints differ by at most 1e-5 m (as two
    serial runs do), 78 s -> 49 s. WB_PEOPLE_SERIAL=1 uses track_bodies_serial."""
    if os.environ.get("WB_PEOPLE_SERIAL") == "1":
        return track_bodies_serial(frames, Ks, keyframes, key_size)
    import cv2

    processor, model, torch = sam3()
    estimator, _ = body()
    count, height, width = frames.shape[:3]
    eval_size = (EVAL_WIDTH, int(round(height * EVAL_WIDTH / width)))
    keyset = set(keyframes)
    session = processor.init_video_session(
        video=list(frames), inference_device="cuda", video_storage_device="cpu", processing_device="cpu", dtype=torch.bfloat16
    )
    session = processor.add_text_prompt(session, "person")
    work: queue.Queue = queue.Queue(maxsize=8)
    failed = []

    def tracker():
        """SAM 3 on its own stream: each frame's masks, boxes and scores, in order."""
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                for output in model.propagate_in_video_iterator(session):
                    result = processor.postprocess_outputs(session, output)
                    ids = result["object_ids"].tolist()
                    if not ids:
                        continue
                    work.put((output.frame_idx, ids, result["masks"].cpu().numpy(), result["boxes"].float().cpu().numpy(),
                              result["scores"].float().cpu().numpy()))
        except BaseException as error:  # handed to the main thread
            failed.append(error)
        finally:
            work.put(None)

    # SAM 3D Body empties the CUDA cache on every image: a device-wide sync that stalls the tracker's stream. It frees
    # memory only (no effect on results), so it is skipped while both run, and done once at the end.
    empty_cache, torch.cuda.empty_cache = torch.cuda.empty_cache, lambda: None
    thread = threading.Thread(target=tracker, daemon=True)
    thread.start()
    tracks = {}
    def finish(pending):
        outs_per_frame = body_frames(estimator, torch, [(frames[f], boxes[keep], masks[keep], torch.tensor(Ks[f][None], dtype=torch.float32))
                                                        for f, ids, masks, boxes, scores, keep in pending])
        for (frame, ids, masks, boxes, scores, keep), outs in zip(pending, outs_per_frame):
            for i, out in zip(keep, outs):
                track = tracks.setdefault(ids[i], {"frames": [], "keypoints": [], "surface": {}, "key_masks": {}, "eval": {}, "boxes": [], "scores": []})
                points = out["pred_keypoints_3d"] + out["pred_cam_t"]
                track["frames"].append(frame)
                track["keypoints"].append(points.astype(np.float32))
                track["boxes"].append(boxes[i])
                track["scores"].append(float(scores[i]))
                small = cv2.resize(masks[i].astype(np.uint8), eval_size, interpolation=cv2.INTER_NEAREST).astype(bool)
                track["eval"][frame] = np.packbits(small)
                if frame in keyset:
                    depth = surface_depth(out["pred_vertices"] + out["pred_cam_t"], Ks[frame], masks[i])
                    if depth is not None:
                        track["surface"][frame] = depth
                    key_h, key_w = key_size
                    track["key_masks"][frame] = cv2.resize(masks[i].astype(np.uint8), (key_w, key_h), interpolation=cv2.INTER_NEAREST).astype(bool)

    pending = []
    with torch.cuda.stream(torch.cuda.Stream()):
        while (item := work.get()) is not None:
            frame, ids, masks, boxes, scores = item
            for i in range(len(ids)):
                masks[i], boxes[i] = main_regions(masks[i], boxes[i])
            areas = masks.reshape(len(ids), -1).mean(axis=1)
            keep = [i for i in range(len(ids)) if areas[i] >= MIN_AREA]
            if not keep:
                continue
            if pending and (len(pending) + 1) * max(len(keep), max(len(p[5]) for p in pending)) > CROPS:
                finish(pending)
                pending = []
            pending.append((frame, ids, masks, boxes, scores, keep))
        if pending:
            finish(pending)
    thread.join()
    torch.cuda.empty_cache = empty_cache
    if failed:
        raise failed[0]
    for track in tracks.values():
        order = np.argsort(track["frames"])
        track["frames"] = np.asarray(track["frames"])[order]
        track["keypoints"] = np.stack(track["keypoints"])[order]
        track["boxes"] = np.stack(track["boxes"])[order]
        track["scores"] = np.asarray(track["scores"])[order]
    session = None
    torch.cuda.empty_cache()
    return tracks


def embed_tracks(frames: np.ndarray, tracks: dict[int, dict], dino, samples: int = 8) -> None:
    """Adds "embedding" (DINOv2 on masked crops) and "top_rgb" to each track, for identities across shots."""
    processor, model, torch = dino()
    for track in tracks.values():
        picks = np.linspace(0, len(track["frames"]) - 1, min(samples, len(track["frames"]))).round().astype(int)
        crops, tops = [], []
        for pick in picks:
            frame = int(track["frames"][pick])
            x0, y0, x1, y1 = track["boxes"][pick]
            image = frames[frame]
            height, width = image.shape[:2]
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(width, int(x1) + 1), min(height, int(y1) + 1)
            if x1 - x0 < 8 or y1 - y0 < 16:
                continue
            crop = image[y0:y1, x0:x1]
            crops.append(crop)
            chest = crop[int(0.22 * len(crop)) : max(int(0.22 * len(crop)) + 1, int(0.48 * len(crop))),
                         int(0.35 * crop.shape[1]) : max(1, int(0.65 * crop.shape[1]))]
            tops.append(np.median(chest.reshape(-1, 3), axis=0) / 255.0)
        if not crops:
            track["embedding"], track["top_rgb"] = None, None
            continue
        inputs = processor(images=crops, return_tensors="pt").to("cuda")
        with torch.no_grad():
            features = model(**inputs).pooler_output
        features = torch.nn.functional.normalize(features, dim=-1).mean(dim=0)
        track["embedding"] = (features / features.norm()).cpu().numpy()
        track["top_rgb"] = np.median(tops, axis=0)
