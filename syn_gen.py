import json
import random
import math
import shutil
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import xrfeitoria as xf
from xrfeitoria.data_structure.models import RenderPass, SequenceTransformKey as SeqTransKey
from xrfeitoria.utils import setup_logger
from xrfeitoria.utils.anim import load_amass_motion
from xrfeitoria.rpc import remote_blender


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent

ACTORS_JSON      = BASE_DIR / "actors.json"
MOTIONS_JSON     = BASE_DIR / "motions.json"
BACKGROUNDS_JSON = BASE_DIR / "backgrounds.json"

OUTPUT_PATH = BASE_DIR / "Synthetic_Images"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

TEMP_RENDER = OUTPUT_PATH / "temp_render"

BLENDER_PATH   = "/home/isuru/blender-3.6.0-linux-x64/blender"

SEQ_NAME       = "multi_actor_scene"
N_FRAMES       = 20
FPS            = 30
RESOLUTION     = (1280, 720)
RENDER_ENGINE  = "CYCLES"
RENDER_SAMPLES = 32

ORBIT_RADIUS = 6.0
ORBIT_HEIGHT = 1.6
CAMERA_FOV   = 90.0
MIN_SPACING  = 2.2

IMAGES_PER_BACKGROUND = 100
MIN_BBOX_AREA         = 0.002


# ─────────────────────────────────────────────
# LOGGER SETUP
# ─────────────────────────────────────────────

def setup_custom_logger():
    """
    Setup logger that:
    - Prints colored output to terminal
    - Saves plain text to a log file with timestamp
    """
    # Log file name includes timestamp so each run has unique log
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file   = BASE_DIR / f"render_{timestamp}.log"

    # Create logger
    logger = logging.getLogger("syn_gen")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # ── File handler — plain text, no colors ─────────────────────────────────
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)

    # ── Console handler — colored output ─────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    class ColorFormatter(logging.Formatter):
        COLORS = {
            "DEBUG":    "\033[36m",    # cyan
            "INFO":     "\033[32m",    # green
            "WARNING":  "\033[33m",    # yellow
            "ERROR":    "\033[31m",    # red
            "CRITICAL": "\033[35m",    # magenta
        }
        RESET = "\033[0m"
        BOLD  = "\033[1m"

        def format(self, record):
            color = self.COLORS.get(record.levelname, self.RESET)
            time  = datetime.now().strftime("%H:%M:%S")
            return f"{color}{self.BOLD}[{time}]{self.RESET} {color}{record.getMessage()}{self.RESET}"

    console_handler.setFormatter(ColorFormatter())

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Log file: {log_file}")
    return logger, log_file


def log_section(logger, title: str):
    """Print a clearly visible section header."""
    logger.info("=" * 60)
    logger.info(f"  {title}")
    logger.info("=" * 60)


def log_progress(logger, current: int, total: int, label: str = ""):
    """Print a progress bar."""
    pct   = int((current / total) * 20)
    bar   = "█" * pct + "░" * (20 - pct)
    logger.info(f"  [{bar}] {current}/{total} {label}")


# ─────────────────────────────────────────────
# ID EXTRACTORS
# ─────────────────────────────────────────────

def get_actor_id(actor_rel: str) -> str:
    return Path(actor_rel).parent.name

def get_motion_id(motion_rel: str) -> str:
    return Path(motion_rel).stem


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_stencil_value(actor_index: int, total_actors: int) -> int:
    return max(1, int((actor_index + 1) * 255 / (total_actors + 1)))


def get_random_positions(n: int, min_spacing: float = MIN_SPACING, max_attempts: int = 1000):
    positions = []
    attempts  = 0
    while len(positions) < n:
        if attempts > max_attempts:
            raise RuntimeError(f"Could not place {n} actors with min_spacing={min_spacing}m.")
        candidate = (random.uniform(-8.0, 8.0), random.uniform(-8.0, 8.0), 0.0)
        too_close = any(
            math.sqrt((candidate[0] - p[0])**2 + (candidate[1] - p[1])**2) < min_spacing
            for p in positions
        )
        if not too_close:
            positions.append(candidate)
        attempts += 1
    return positions


def distance(loc_a: tuple, loc_b: tuple) -> float:
    return round(math.sqrt(sum((a - b) ** 2 for a, b in zip(loc_a, loc_b))), 4)


def count_existing_images(img_dir: Path) -> int:
    if not img_dir.exists():
        return 0
    return len(list(img_dir.glob("*.png")))


def mask_to_bboxes(mask_path: Path):
    mask   = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    H, W   = mask.shape
    bboxes = {}
    for val in np.unique(mask):
        if val == 0:
            continue
        ys, xs = np.where(mask == val)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bboxes[int(val)] = (
            round((x1 + x2) / 2 / W, 6),
            round((y1 + y2) / 2 / H, 6),
            round((x2 - x1) / W, 6),
            round((y2 - y1) / H, 6),
        )
    return bboxes


def is_bbox_valid(bbox: tuple) -> bool:
    _, _, bw, bh = bbox
    return (bw * bh) >= MIN_BBOX_AREA


def save_metadata(
    image_name, bg_meta,
    cam_location, cam_rotation, orbit_angle_deg,
    actor_infos, bboxes, out_dir,
    n_actors_total,
):
    stem = Path(image_name).stem

    actors_meta = []
    n_visible   = 0
    n_valid     = 0

    for info in actor_infos:
        stencil   = info["stencil_value"]
        bbox      = bboxes.get(stencil)
        visible   = bbox is not None
        valid     = visible and is_bbox_valid(bbox)
        bbox_area = round(bbox[2] * bbox[3], 6) if bbox else None

        if visible: n_visible += 1
        if valid:   n_valid   += 1

        actors_meta.append({
            "actor_id":           info["actor_id"],
            "motion_id":          info["motion_id"],
            "stencil_value":      stencil,
            "location":           [round(v, 4) for v in info["location"]],
            "rotation_yaw_deg":   round(info["rotation_yaw_deg"], 2),
            "distance_to_camera": distance(info["location"], cam_location),
            "visible":            visible,
            "valid_for_training": valid,
            "bbox_area":          bbox_area,
            "yolo_bbox":          list(bbox) if bbox else None,
        })

    meta = {
        "image_file": image_name,
        "mask_file":  f"{stem}.png",
        "label_file": f"{stem}.txt",

        "background_id":   bg_meta.get("background_id",  ""),
        "background_file": bg_meta.get("file_path",      ""),
        "location":        bg_meta.get("location",       "unknown"),
        "weather":         bg_meta.get("weather",        "unknown"),
        "time_of_day":     bg_meta.get("time_of_day",    "unknown"),
        "outdoor":         bg_meta.get("outdoor",        True),
        "source_link":     bg_meta.get("source_link",    None),

        "render_engine":  RENDER_ENGINE,
        "render_samples": RENDER_SAMPLES,
        "resolution":     list(RESOLUTION),

        "camera": {
            "location":        [round(v, 4) for v in cam_location],
            "rotation":        [round(v, 4) for v in cam_rotation],
            "fov":             CAMERA_FOV,
            "orbit_radius":    ORBIT_RADIUS,
            "orbit_height":    ORBIT_HEIGHT,
            "orbit_angle_deg": round(orbit_angle_deg, 2),
        },

        "n_actors_total":          n_actors_total,
        "n_actors_visible":        n_visible,
        "n_actors_valid":          n_valid,
        "min_bbox_area_threshold": MIN_BBOX_AREA,

        "actors": actors_meta,
    }

    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))


# ─────────────────────────────────────────────
# REMOTE BLENDER HELPERS
# ─────────────────────────────────────────────

@remote_blender()
def apply_scale(actor_name: str):
    import bpy
    obj = bpy.data.objects.get(actor_name)
    if obj:
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(scale=True)


@remote_blender()
def enable_object_index_pass():
    import bpy
    for scene in bpy.data.scenes:
        for view_layer in scene.view_layers:
            view_layer.use_pass_object_index = True


@remote_blender()
def set_object_pass_index(actor_name: str, index: int):
    import bpy
    obj = bpy.data.objects.get(actor_name)
    if obj:
        obj.pass_index = index
    for child in bpy.data.objects:
        if child.parent and child.parent.name == actor_name:
            child.pass_index = index


@remote_blender()
def clear_scene():
    import bpy
    bpy.ops.object.select_all(action='DESELECT')
    for obj in list(bpy.data.objects):
        if obj.type in ('MESH', 'ARMATURE', 'EMPTY'):
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_recursive=True)


@remote_blender()
def enable_gpu_rendering():
    import bpy
    prefs  = bpy.context.preferences
    cycles = prefs.addons['cycles'].preferences
    try:
        cycles.compute_device_type = 'OPTIX'
        cycles.get_devices()
        for device in cycles.devices:
            device.use = True
        print("  OptiX enabled.")
    except Exception:
        cycles.compute_device_type = 'CUDA'
        cycles.get_devices()
        for device in cycles.devices:
            device.use = True
        print("  CUDA enabled.")
    for scene in bpy.data.scenes:
        scene.cycles.device = 'GPU'


@remote_blender()
def set_render_performance():
    import bpy
    for scene in bpy.data.scenes:
        scene.cycles.use_auto_tile       = True
        scene.cycles.tile_size           = 2048
        scene.render.threads_mode        = 'AUTO'
        scene.render.use_persistent_data = True


# ─────────────────────────────────────────────
# RENDER ONE BATCH
# ─────────────────────────────────────────────

def render_batch(xf_runner, actors_list, motions_list, logger):
    n_actors       = random.randint(5, min(8, len(actors_list)))
    actors_sample  = random.sample(actors_list,  n_actors)
    motions_sample = random.sample(motions_list, n_actors)
    positions      = get_random_positions(n_actors)

    logger.info(f"  → Spawning {n_actors} actors...")

    actor_infos = []

    with xf_runner.sequence(seq_name=SEQ_NAME, seq_length=N_FRAMES) as seq:

        for i, (actor_rel, motion_rel) in enumerate(zip(actors_sample, motions_sample)):
            actor_path  = BASE_DIR / actor_rel
            motion_path = BASE_DIR / motion_rel

            stencil    = get_stencil_value(i, n_actors)
            actor_id   = get_actor_id(actor_rel)
            motion_id  = get_motion_id(motion_rel)
            random_yaw = random.uniform(0, 360)

            logger.info(f"    Actor {i+1}/{n_actors}: id={actor_id}  motion={motion_id}  stencil={stencil}  yaw={random_yaw:.0f}°")

            actor = xf_runner.Actor.import_from_file(
                file_path=actor_path,
                location=(0, 0, 0),
                rotation=(0, 0, random_yaw),
                stencil_value=stencil,
            )

            apply_scale(actor.name)
            set_object_pass_index(actor.name, stencil)

            motion = load_amass_motion(motion_path)
            motion.convert_fps(FPS)
            motion.sample_motion(N_FRAMES)
            xf_runner.utils.apply_motion_data_to_actor(
                motion_data=motion.get_motion_data(),
                actor_name=actor.name,
            )
            actor.location = positions[i]

            actor_infos.append({
                "actor_id":         actor_id,
                "motion_id":        motion_id,
                "stencil_value":    stencil,
                "location":         positions[i],
                "rotation_yaw_deg": random_yaw,
            })

        enable_object_index_pass()

        cam_keys   = []
        orbit_keys = []
        for i in range(N_FRAMES):
            angle_deg = (360.0 / N_FRAMES) * i
            angle_rad = math.radians(angle_deg)
            loc = (
                ORBIT_RADIUS * math.cos(angle_rad),
                ORBIT_RADIUS * math.sin(angle_rad),
                ORBIT_HEIGHT,
            )
            rot = xf_runner.utils.get_rotation_to_look_at(location=loc, target=(0, 0, 0))
            cam_keys.append({"frame": i, "location": loc, "rotation": rot, "angle_deg": angle_deg})
            orbit_keys.append(SeqTransKey(frame=i, location=loc, rotation=rot, interpolation="LINEAR"))

        camera = seq.spawn_camera_with_keys(transform_keys=orbit_keys, fov=CAMERA_FOV)

        logger.info(f"  → Camera orbit: {N_FRAMES} angles, every {360/N_FRAMES:.1f}°")
        logger.info(f"  → Starting render: {N_FRAMES} frames @ {RENDER_SAMPLES} samples...")

        seq.add_to_renderer(
            output_path=TEMP_RENDER,
            resolution=RESOLUTION,
            render_passes=[RenderPass("img", "png"), RenderPass("mask", "png")],
            render_engine=RENDER_ENGINE,
            render_samples=RENDER_SAMPLES,
            arrange_file_structure=True,
        )

    xf_runner.render()
    logger.info(f"  → Render complete ✓")
    return cam_keys, camera, actor_infos


# ─────────────────────────────────────────────
# PROCESS BATCH FRAMES
# ─────────────────────────────────────────────

def process_batch(cam_keys, camera, actor_infos,
                  bg_meta,
                  img_out, mask_out, lbl_out, meta_out,
                  start_index, logger):

    background_id = bg_meta["background_id"]
    cam_name      = camera.name
    seq_temp_dir  = TEMP_RENDER / SEQ_NAME
    img_cam_dir   = seq_temp_dir / "img"  / cam_name
    mask_cam_dir  = seq_temp_dir / "mask" / cam_name

    if not mask_cam_dir.exists():
        logger.warning(f"  Mask folder not found: {mask_cam_dir}")
        return 0

    saved = 0

    for frame_idx, key in enumerate(cam_keys):
        frame_file = f"{frame_idx:04d}.png"
        img_path   = img_cam_dir  / frame_file
        mask_path  = mask_cam_dir / frame_file

        if not img_path.exists() or not mask_path.exists():
            logger.warning(f"  Missing frame {frame_file}, skipping.")
            continue

        global_idx = start_index + saved
        file_name  = f"{background_id}_{global_idx:06d}.png"
        stem       = Path(file_name).stem

        shutil.copy2(img_path,  img_out  / file_name)
        shutil.copy2(mask_path, mask_out / file_name)

        bboxes = mask_to_bboxes(mask_path)

        yolo_lines = [
            f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for cx, cy, bw, bh in bboxes.values()
        ]
        (lbl_out / f"{stem}.txt").write_text(
            "\n".join(yolo_lines) + "\n" if yolo_lines else ""
        )

        save_metadata(
            image_name      = file_name,
            bg_meta         = bg_meta,
            cam_location    = key["location"],
            cam_rotation    = key["rotation"],
            orbit_angle_deg = key["angle_deg"],
            actor_infos     = actor_infos,
            bboxes          = bboxes,
            out_dir         = meta_out,
            n_actors_total  = len(actor_infos),
        )

        logger.info(f"  Saved: {file_name} | {len(yolo_lines)} actors labeled | angle={key['angle_deg']:.1f}°")
        saved += 1

    shutil.rmtree(TEMP_RENDER, ignore_errors=True)
    return saved


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    logger, log_file = setup_custom_logger()

    # Suppress xrfeitoria's own logger to avoid duplicate output
    xrf_logger = setup_logger(level="WARNING")

    log_section(logger, "SYNTHETIC DATASET GENERATOR")
    logger.info(f"Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Log file: {log_file}")

    with open(ACTORS_JSON)      as f: actors_list      = json.load(f)["actors"]
    with open(MOTIONS_JSON)     as f: motions_list     = json.load(f)["motions"]
    with open(BACKGROUNDS_JSON) as f: backgrounds_list = json.load(f)["backgrounds"]

    log_section(logger, "CONFIGURATION")
    logger.info(f"Backgrounds       : {len(backgrounds_list)}")
    logger.info(f"Actors available  : {len(actors_list)}")
    logger.info(f"Motions available : {len(motions_list)}")
    logger.info(f"Images/background : {IMAGES_PER_BACKGROUND}")
    logger.info(f"Frames/batch      : {N_FRAMES}")
    logger.info(f"Render samples    : {RENDER_SAMPLES}")
    logger.info(f"Resolution        : {RESOLUTION[0]}×{RESOLUTION[1]}")
    logger.info(f"Output            : {OUTPUT_PATH}")

    log_section(logger, "STARTING BLENDER")
    xf_runner = xf.init_blender(
        exec_path=BLENDER_PATH,
        background=True,
        new_process=True,
    )

    logger.info("Enabling GPU (OptiX → CUDA fallback)...")
    enable_gpu_rendering()
    logger.info("Optimizing render performance...")
    set_render_performance()
    logger.info("GPU + CPU ready ✓")

    total_images  = 0
    start_time    = datetime.now()

    try:
        for bg_index, bg_meta in enumerate(backgrounds_list):

            hdr_rel       = bg_meta.get("file_path", "")
            background_id = bg_meta.get("background_id", "")
            time_of_day   = bg_meta.get("time_of_day",  "unknown")
            weather       = bg_meta.get("weather",      "unknown")
            location      = bg_meta.get("location",     "unknown")
            outdoor       = bg_meta.get("outdoor",      True)
            source_link   = bg_meta.get("source_link",  None)

            if not hdr_rel or not background_id:
                logger.warning(f"[{bg_index}] Missing file_path or background_id — skipping.")
                continue

            hdr_path = BASE_DIR / hdr_rel
            if not hdr_path.exists():
                logger.warning(f"[{bg_index}] HDR not found — skipping: {hdr_path}")
                continue

            img_out  = OUTPUT_PATH / "images"      / background_id
            mask_out = OUTPUT_PATH / "mask_images" / background_id
            lbl_out  = OUTPUT_PATH / "labels"      / background_id
            meta_out = OUTPUT_PATH / "meta"        / background_id

            for folder in [img_out, mask_out, lbl_out, meta_out]:
                folder.mkdir(parents=True, exist_ok=True)

            already_done = count_existing_images(img_out)
            if already_done >= IMAGES_PER_BACKGROUND:
                logger.info(f"[{bg_index+1}/{len(backgrounds_list)}] {background_id} — already complete ({already_done} images) ✓")
                total_images += already_done
                continue

            log_section(logger, f"BACKGROUND {bg_index+1}/{len(backgrounds_list)}")
            logger.info(f"  ID          : {background_id}")
            logger.info(f"  Weather     : {weather}")
            logger.info(f"  Location    : {location}")
            logger.info(f"  Time of day : {time_of_day}")
            logger.info(f"  Outdoor     : {outdoor}")
            logger.info(f"  Progress    : {already_done}/{IMAGES_PER_BACKGROUND} images done")

            logger.info(f"  Loading HDR : {hdr_path.name}")
            xf_runner.utils.set_hdr_map(hdr_map_path=hdr_path)
            logger.info(f"  HDR loaded ✓")

            images_this_bg = already_done
            batch_num      = 0
            batches_needed = math.ceil((IMAGES_PER_BACKGROUND - already_done) / N_FRAMES)

            while images_this_bg < IMAGES_PER_BACKGROUND:
                batch_num  += 1
                start_index = images_this_bg

                logger.info("")
                logger.info(f"  ── Batch {batch_num}/{batches_needed} ──────────────────────────")
                log_progress(logger, images_this_bg, IMAGES_PER_BACKGROUND, "images")

                try:
                    cam_keys, camera, actor_infos = render_batch(
                        xf_runner, actors_list, motions_list, logger
                    )

                    logger.info(f"  → Processing frames...")
                    saved = process_batch(
                        cam_keys    = cam_keys,
                        camera      = camera,
                        actor_infos = actor_infos,
                        bg_meta     = bg_meta,
                        img_out     = img_out,
                        mask_out    = mask_out,
                        lbl_out     = lbl_out,
                        meta_out    = meta_out,
                        start_index = start_index,
                        logger      = logger,
                    )

                    images_this_bg += saved
                    total_images   += saved

                    elapsed = (datetime.now() - start_time).seconds // 60
                    logger.info(f"  → Batch {batch_num} done: +{saved} images")
                    log_progress(logger, images_this_bg, IMAGES_PER_BACKGROUND, "images this background")
                    logger.info(f"  → Total images so far: {total_images} | Elapsed: {elapsed} min")

                except Exception as e:
                    logger.error(f"  ✗ Batch {batch_num} failed: {e}")
                    shutil.rmtree(TEMP_RENDER, ignore_errors=True)

                finally:
                    try:
                        clear_scene()
                        logger.info(f"  → Scene cleared ✓")
                    except Exception:
                        pass

            logger.info("")
            logger.info(f"  ✓ {background_id} COMPLETE — {images_this_bg} images saved")

    finally:
        xf_runner.close()
        shutil.rmtree(TEMP_RENDER, ignore_errors=True)

    elapsed_total = (datetime.now() - start_time).seconds // 60
    log_section(logger, "COMPLETE")
    logger.info(f"Total images generated : {total_images}")
    logger.info(f"Total time             : {elapsed_total} minutes")
    logger.info(f"Dataset saved to       : {OUTPUT_PATH}")
    logger.info(f"Log saved to           : {log_file}")


if __name__ == "__main__":
    main()