import ast
import importlib.util
import sys
import types
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def scriptpath(name):
    paths = [ROOT / (name + ".py")]
    paths.extend(ROOT / f"{name}({i}).py" for i in range(1, 3))

    for path in paths:
        if path.is_file():
            return path

    raise FileNotFoundError(f"Put {name}.py next to main.py")


def readtree(path):
    with tokenize.open(str(path)) as source:
        return ast.parse(source.read(), filename=str(path))


def load_scripts():
    path = scriptpath("handtrack")
    spec = importlib.util.spec_from_file_location("handtrack", path)
    handtrack = importlib.util.module_from_spec(spec)
    sys.modules["handtrack"] = handtrack
    spec.loader.exec_module(handtrack)
    path = scriptpath("gestures")
    tree = readtree(path)
    nodes = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "history"
            for target in node.targets
        ):
            nodes.append(node)

    gestures = types.ModuleType("gestures")
    gestures.__file__ = str(path)
    sys.modules["gestures"] = gestures
    compiled = compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")
    exec(compiled, gestures.__dict__)

    for name in ("ges", "stable", "head", "history"):
        if not hasattr(gestures, name):
            raise RuntimeError(f"Missing {name} in {path.name}")

    return handtrack, gestures


def detection_settings():
    path = scriptpath("detect")
    tree = readtree(path)
    mdpath = None
    track_options = None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Name) and node.func.id == "YOLO":
            if node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str):
                    mdpath = Path(node.args[0].value)

        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "m"
            and node.func.attr == "track"
        ):
            if any(option.arg is None for option in node.keywords):
                raise RuntimeError("Non-literal **kwargs in detect.py")

            track_options = {
                option.arg: ast.literal_eval(option.value)
                for option in node.keywords
            }

    if mdpath is None or track_options is None:
        raise RuntimeError("Could not find YOLO(...) and m.track(...) in detect.py")

    if not mdpath.is_absolute():
        mdpath = ROOT / mdpath

    return mdpath, track_options


def clipbox(box, shape, padding=0):
    x1, y1, x2, y2 = map(int, box)
    h, w = shape[:2]

    if x2 <= x1 or y2 <= y1:
        return None

    padx = int((x2 - x1) * padding)
    pady = int((y2 - y1) * padding)

    x1 = max(0, min(w, x1 - padx))
    x2 = max(0, min(w, x2 + padx))
    y1 = max(0, min(h, y1 - pady))
    y2 = max(0, min(h, y2 + pady))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def main():
    import cv2
    import numpy as np
    import math
    import pyautogui
    from ultralytics import YOLO

    handtrack, gestures = load_scripts()

    from handtrack import maskcreate, handcontour, center, isfingers
    from gestures import stable, head

    mdpath, track_options = detection_settings()
    if not mdpath.is_file():
        raise FileNotFoundError(f"Model not found: {mdpath}")

    m = YOLO(str(mdpath))
    if m.names[0] != "face" or m.names[1] != "hand":
        raise RuntimeError(f"Expected 0=face, 1=hand; got {m.names}")

    screenw, screenh = pyautogui.size()
    pyautogui.PAUSE = 0.01
    pyautogui.FAILSAFE = True

    alpha = handtrack.alpha
    prex = None
    prey = None
    mouseen = False
    bluren = True
    driverid = None

    c = cv2.VideoCapture(0)

    try:
        if not c.isOpened():
            raise RuntimeError("Camera is not available")

        while c.isOpened():
            y, frame = c.read()
            if not y:
                break

            frame = cv2.flip(frame, 1)
            outp = frame.copy()
            h, w = frame.shape[:2]

            res = m.track(frame, **track_options)[0]

            mask = np.zeros((h, w), dtype=np.uint8)
            faces = []
            hands = []
            handids = set()

            if res.boxes is not None:
                for box in res.boxes:
                    cls = int(box.cls.item())
                    coords = clipbox(box.xyxy[0].int().tolist(), frame.shape)
                    if coords is None:
                        continue

                    if cls == 0:
                        faces.append((box, coords))
                    elif cls == handtrack.handclss:
                        hands.append((box, coords))

            for box, coords in faces:
                x1, y1, x2, y2 = coords
                if bluren:
                    head(outp, x1, y1, x2, y2)
                else:
                    cv2.rectangle(outp, (x1, y1), (x2-1, y2-1), (0,200,255), 2)
                    cv2.putText(outp, "Face", (x1, max(20, y1-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,255), 2)

            validhands = []

            for box, coords in hands:
                x1, y1, x2, y2 = coords
                name = stable(frame[y1:y2, x1:x2], box)

                if name.lower() in ("unknown", "unkw", "uknown"):
                    name = "Unknown"

                handid = int(box.id.item()) if box.id is not None else None
                if handid is not None:
                    handids.add(handid)

                handbox = clipbox(coords, frame.shape, padding=0.1)

                handmask = maskcreate(frame, handbox)
                mask = cv2.bitwise_or(mask, handmask)
                hand = handcontour(handmask, handbox)
                fingers = []

                if hand is not None:
                    cent, r = center(handmask, hand)
                    if r > 0:
                        rx, ry = cent
                        fingers = isfingers(hand, rx, ry)

                        cv2.drawContours(outp, [hand], -1, (0,255,0), 2)
                        cv2.circle(outp, cent, int(r), (0,255,0), 2)
                        cv2.circle(outp, cent, 5, (0,0,255), -1)

                        for fx, fy in fingers:
                            cv2.circle(outp, (fx,fy), 6, (255,0,0), -1)
                            cv2.line(outp, cent, (fx,fy), (255,0,0), 2)

                        validhands.append(
                            (handid, cent, float(box.conf.item()))
                        )

                cv2.rectangle(outp, (x1,y1), (x2-1,y2-1), (0,255,0), 2)

                ident = str(handid) if handid is not None else "?"
                label = f"Hand {ident}: {name} F:{len(fingers)} {float(box.conf.item()):.2f}"
                cv2.putText(outp, label, (x1,max(20,y1-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            for handid in list(gestures.history):
                if handid not in handids:
                    del gestures.history[handid]

            driver = None
            if validhands:
                if driverid is not None:
                    driver = next(
                        (item for item in validhands if item[0] == driverid),
                        None,
                    )
                    if driver is None:
                        # Avoid a sudden cursor jump when switching hands.
                        mouseen = False
                        prex = None
                        prey = None

                if driver is None:
                    if prex is not None and prey is not None:
                        driver = min(
                            validhands,
                            key=lambda item: math.dist(item[1], (prex, prey)),
                        )
                    else:
                        driver = max(validhands, key=lambda item: item[2])

            if driver is None:
                driverid = None
                prex = None
                prey = None
                mouseen = False
            else:
                driverid, (rx, ry), _ = driver

                if prex is None or prey is None:
                    prex, prey = float(rx), float(ry)
                else:
                    prex += alpha * (rx - prex)
                    prey += alpha * (ry - prey)

                cx, cy = int(prex), int(prey)
                cv2.circle(outp, (cx,cy), 7, (0,165,255), 2)

                if mouseen:
                    mx = np.interp(cx, (0,max(1,w-1)), (1,screenw-2))
                    my = np.interp(cy, (0,max(1,h-1)), (1,screenh-2))
                    try:
                        pyautogui.moveTo(int(mx), int(my))
                    except pyautogui.FailSafeException:
                        mouseen = False

            cv2.putText(outp, f"Hands: {len(hands)}  Faces: {len(faces)}",
                        (10,24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            status = "ON" if mouseen else "OFF"
            blurstatus = "ON" if bluren else "OFF"

            cv2.putText(outp, f"M Mouse: {status} | B Blur: {blurstatus} | Q/ESC Exit",
                        (10,h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            cv2.imshow("AI Mouse Controller", outp)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xff
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("m"), ord("M")) and driver is not None:
                mouseen = not mouseen
            elif key in (ord("b"), ord("B")):
                bluren = not bluren

    finally:
        c.release()
        cv2.destroyAllWindows()
        gestures.history.clear()


if __name__ == "__main__":
    main()
