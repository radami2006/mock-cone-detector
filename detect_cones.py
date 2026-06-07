from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TypedDict

import cv2
from ultralytics import YOLO
from ultralytics.engine.results import Results


class ConeDetection(TypedDict):
    xyxy: list[float]
    confidence: float
    center: tuple[int, int]
    area: float


# Variantes en ingles porque YOLO-World compara contra etiquetas de texto.
CONE_CLASSES = ["traffic cone", "orange traffic cone", "road cone"]
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
BLUE = (255, 0, 0)
ORANGE = (0, 140, 255)
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def parse_source(value: str) -> int | str:
    if value.isdigit():
        return int(value)
    return value


def is_image_source(value: str) -> bool:
    return Path(value).suffix.lower() in IMAGE_EXTENSIONS


def is_image_folder_source(value: str) -> bool:
    path = Path(value)
    if not path.is_dir():
        return False
    return any(file.suffix.lower() in IMAGE_EXTENSIONS for file in path.iterdir())


def should_wait_for_key(source: str) -> bool:
    return is_image_source(source) or is_image_folder_source(source)


def is_webcam_source(source: str) -> bool:
    return source.isdigit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detector simple de conos con YOLO-World."
    )
    display_group = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--source",
        default="0",
        help="Imagen, video, carpeta, URL o indice de webcam. Por defecto: 0.",
    )
    parser.add_argument(
        "--model",
        default="yolov8s-worldv2.pt",
        help="Pesos YOLO. Por defecto usa YOLO-World preentrenado.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Confianza minima para mostrar detecciones.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=480,
        help="Tamano de inferencia.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo para YOLO, por ejemplo '0' para GPU CUDA o 'cpu'.",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Usa FP16 en GPU compatible. Puede mejorar FPS.",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=640,
        help="Ancho de captura de webcam.",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=480,
        help="Alto de captura de webcam.",
    )
    parser.add_argument(
        "--camera-fps",
        type=int,
        default=30,
        help="FPS solicitados a la webcam.",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        help=(
            "Ejecuta YOLO cada N frames de webcam. "
            "Sube a 2 o 3 para ganar fluidez."
        ),
    )
    display_group.add_argument(
        "--show",
        dest="show",
        action="store_true",
        help="Muestra una ventana grafica. Es el comportamiento por defecto.",
    )
    display_group.add_argument(
        "--no-show",
        dest="show",
        action="store_false",
        help="No abre ventana grafica.",
    )
    parser.set_defaults(show=True)
    parser.add_argument(
        "--save",
        action="store_true",
        help="Guarda frames/imagenes anotadas. Por defecto no guarda nada.",
    )
    parser.add_argument(
        "--select",
        choices=("confidence", "area"),
        default="confidence",
        help="Como elegir los dos conos si hay mas de dos.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Limite de frames a procesar. 0 significa sin limite.",
    )
    parser.add_argument(
        "--out",
        default="runs/cone_detector",
        help="Directorio de salida para imagenes/videos anotados.",
    )
    return parser


def box_center(box_xyxy: list[float]) -> tuple[int, int]:
    x1, y1, x2, y2 = box_xyxy
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def box_area(box_xyxy: list[float]) -> float:
    x1, y1, x2, y2 = box_xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def collect_cones(result: Results) -> list[ConeDetection]:
    cones: list[ConeDetection] = []
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist()
        confidence = float(box.conf[0])
        cones.append(
            {
                "xyxy": xyxy,
                "confidence": confidence,
                "center": box_center(xyxy),
                "area": box_area(xyxy),
            }
        )
    return cones


def select_two_cones(cones: list[ConeDetection], mode: str) -> list[ConeDetection]:
    if mode == "area":
        return sorted(cones, key=lambda cone: cone["area"], reverse=True)[:2]
    return sorted(cones, key=lambda cone: cone["confidence"], reverse=True)[:2]


def midpoint(point_a: tuple[int, int], point_b: tuple[int, int]) -> tuple[int, int]:
    return int((point_a[0] + point_b[0]) / 2), int((point_a[1] + point_b[1]) / 2)


def draw_cone_areas(image, cones: list[ConeDetection]) -> None:
    overlay = image.copy()
    for cone in cones:
        x1, y1, x2, y2 = [int(value) for value in cone["xyxy"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), ORANGE, -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), ORANGE, 3)

    cv2.addWeighted(overlay, 0.25, image, 0.75, 0, image)


def draw_window_help(
    image,
    frame_index: int,
    cone_count: int,
    fps: float | None = None,
) -> None:
    fps_text = "" if fps is None else f" | fps={fps:.1f}"
    text = f"frame {frame_index} | conos={cone_count}{fps_text} | q=salir"
    cv2.rectangle(image, (8, 8), (620, 42), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_midpoint(image, cones: list[ConeDetection]) -> tuple[int, int] | None:
    for index, cone in enumerate(cones, start=1):
        center = cone["center"]
        x, y = center
        cv2.circle(image, center, 6, BLUE, -1)
        cv2.putText(
            image,
            f"C{index}",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            BLUE,
            2,
            cv2.LINE_AA,
        )

    if len(cones) < 2:
        return None

    center_a = cones[0]["center"]
    center_b = cones[1]["center"]
    middle = midpoint(center_a, center_b)
    cv2.line(image, center_a, center_b, GREEN, 2)
    cv2.circle(image, middle, 8, RED, -1)
    cv2.putText(
        image,
        f"mid=({middle[0]}, {middle[1]})",
        (middle[0] + 10, middle[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        YELLOW,
        2,
        cv2.LINE_AA,
    )
    return middle


def output_path(out_dir: Path, result: Results, frame_index: int) -> Path:
    source_name = Path(result.path).stem if result.path else "frame"
    return out_dir / f"{source_name}_{frame_index:06d}.jpg"


def annotate_frame(
    frame,
    cones: list[ConeDetection],
    selected_cones: list[ConeDetection],
    frame_index: int,
    fps: float | None = None,
) -> tuple[object, tuple[int, int] | None]:
    annotated = frame.copy()
    draw_cone_areas(annotated, cones)
    middle = draw_midpoint(annotated, selected_cones)
    draw_window_help(annotated, frame_index, len(cones), fps)
    return annotated, middle


def predict_cones(
    model: YOLO,
    frame,
    args: argparse.Namespace,
) -> list[ConeDetection]:
    # En webcam hacemos la inferencia a mano para reutilizar la ultima deteccion
    # y evitar que la ventana se congele si el modelo tarda mas que la camara.
    result = model.predict(
        frame,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        verbose=False,
    )[0]
    return collect_cones(result)


def run_webcam(model: YOLO, args: argparse.Namespace) -> None:
    camera_index = int(args.source)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara {camera_index}")

    processed = 0
    frames_with_midpoint = 0
    last_cones: list[ConeDetection] = []
    last_selected_cones: list[ConeDetection] = []
    last_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            processed += 1
            infer_every = max(1, args.infer_every)
            if processed == 1 or processed % infer_every == 0:
                last_cones = predict_cones(model, frame, args)
                # Si aparecen muchos conos, nos quedamos con los dos mas utiles
                # para calcular el centro del paso entre ellos.
                last_selected_cones = select_two_cones(last_cones, args.select)

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            fps = instant_fps if fps == 0.0 else (fps * 0.9) + (instant_fps * 0.1)
            last_time = now

            annotated, middle = annotate_frame(
                frame,
                last_cones,
                last_selected_cones,
                processed,
                fps,
            )
            if middle is not None:
                frames_with_midpoint += 1

            cv2.imshow("Detector de conos", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Frames procesados: {processed}")
    print(f"Frames con punto medio: {frames_with_midpoint}")


def main() -> None:
    args = build_parser().parse_args()
    show_window = args.show
    out_dir = Path(args.out) / "predict"
    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    # YOLO-World acepta clases en texto: asi se limita la deteccion a conos
    # aunque el modelo venga entrenado para reconocer muchos objetos.
    model.set_classes(CONE_CLASSES)

    if show_window and is_webcam_source(args.source):
        run_webcam(model, args)
        return

    results = model.predict(
        source=parse_source(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        save=False,
        show=False,
        stream=True,
        verbose=False,
    )

    processed = 0
    frames_with_midpoint = 0
    wait_for_key = should_wait_for_key(args.source)
    for frame_index, result in enumerate(results, start=1):
        cones = collect_cones(result)
        selected_cones = select_two_cones(cones, args.select)
        annotated = result.plot()
        draw_cone_areas(annotated, cones)
        middle = draw_midpoint(annotated, selected_cones)
        if show_window:
            draw_window_help(annotated, frame_index, len(cones))
        if args.save:
            image_path = output_path(out_dir, result, frame_index)
            cv2.imwrite(str(image_path), annotated)

        processed += 1
        if middle is None:
            print(f"frame={frame_index} conos={len(cones)} punto_medio=None")
        else:
            frames_with_midpoint += 1
            print(
                f"frame={frame_index} conos={len(cones)} "
                f"punto_medio=({middle[0]}, {middle[1]})"
            )

        if show_window:
            cv2.imshow("Detector de conos", annotated)
            wait_time = 0 if wait_for_key else 1
            if cv2.waitKey(wait_time) & 0xFF == ord("q"):
                break

        if args.max_frames and processed >= args.max_frames:
            break

    print(f"Frames procesados: {processed}")
    print(f"Frames con punto medio: {frames_with_midpoint}")
    if args.save:
        print(f"Resultados guardados en: {out_dir}")

    if show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
