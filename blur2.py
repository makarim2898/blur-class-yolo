# yolo_blur_tool_v2_fixed.py
# PyQt5 tool: blur selected classes (bbox-only) with preview + filtered browsing + export dataset copy.
# FIXES:
#  - Split paths anchored to user-selected dataset_dir (NOT cwd).
#  - Output structure follows input split root folder name (e.g., "valid" not "val" if input uses valid/).
#  - Split checkbox shown only for keys present in data.yaml (train/val/test).
#  - Strong logging of resolved paths + image counts.
#  - Gaussian strength 1-100 (kernel 3..201) + Mosaic (scale percent).
#
# Requirements:
#   pip install pyqt5 opencv-python pyyaml

from __future__ import annotations

import sys
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QProgressBar, QComboBox, QSlider, QSpinBox, QSplitter,
    QTextEdit, QVBoxLayout, QWidget
)

try:
    import yaml
except Exception:
    yaml = None


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # add ".tif" if you need


# --------------------------- Data types ---------------------------

@dataclass(frozen=True)
class BBoxAnno:
    cls_id: int
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class SplitSpec:
    key_name: str          # YAML key: train/val/test
    images_dir: Path       # absolute resolved images dir
    labels_dir: Path       # absolute resolved labels dir (images_dir.parent/labels)
    split_root_name: str   # folder name that contains images/labels (e.g., "train", "valid", "test")


# --------------------------- Helpers ---------------------------

def is_probably_absolute(p: str) -> bool:
    s = p.strip()
    if not s:
        return False
    if s.startswith("\\\\"):  # UNC
        return True
    if len(s) >= 2 and s[1] == ":":
        return True
    if s.startswith("/"):
        return True
    return False


def ensure_odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def parse_yolo_bbox_label(label_path: Path) -> List[BBoxAnno]:
    annos: List[BBoxAnno] = []
    if not label_path.exists():
        return annos
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return annos
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        annos.append(BBoxAnno(cls_id, x, y, w, h))
    return annos


def norm_bbox_to_xyxy(a: BBoxAnno, W: int, H: int) -> Tuple[int, int, int, int]:
    cx, cy = a.x * W, a.y * H
    bw, bh = a.w * W, a.h * H
    x1 = int(round(cx - bw / 2))
    y1 = int(round(cy - bh / 2))
    x2 = int(round(cx + bw / 2))
    y2 = int(round(cy + bh / 2))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    return x1, y1, x2, y2


def blur_roi_gaussian_inplace(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, strength_1_100: int) -> None:
    if x2 <= x1 or y2 <= y1:
        return
    s = max(1, min(100, int(strength_1_100)))
    k = ensure_odd(2 * s + 1)  # 3..201
    roi = img_bgr[y1:y2 + 1, x1:x2 + 1]
    roi_blur = cv2.GaussianBlur(roi, (k, k), 0)
    img_bgr[y1:y2 + 1, x1:x2 + 1] = roi_blur


def blur_roi_mosaic_inplace(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, scale_percent_1_100: int) -> None:
    if x2 <= x1 or y2 <= y1:
        return
    p = max(1, min(100, int(scale_percent_1_100)))
    scale = p / 100.0
    roi = img_bgr[y1:y2 + 1, x1:x2 + 1]
    h, w = roi.shape[:2]
    small_w = max(1, int(round(w * scale)))
    small_h = max(1, int(round(h * scale)))
    tiny = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)
    img_bgr[y1:y2 + 1, x1:x2 + 1] = mosaic


def overlay_boxes(img_bgr: np.ndarray, annos: List[BBoxAnno], selected: Set[int]) -> np.ndarray:
    out = img_bgr.copy()
    H, W = out.shape[:2]
    for a in annos:
        x1, y1, x2, y2 = norm_bbox_to_xyxy(a, W, H)
        thickness = 3 if a.cls_id in selected else 1
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        cv2.putText(out, str(a.cls_id), (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def apply_blur_preview(img_bgr: np.ndarray, annos: List[BBoxAnno], selected: Set[int], mode: str, strength: int) -> np.ndarray:
    out = img_bgr.copy()
    H, W = out.shape[:2]
    for a in annos:
        if a.cls_id in selected:
            x1, y1, x2, y2 = norm_bbox_to_xyxy(a, W, H)
            if mode == "Mosaic":
                blur_roi_mosaic_inplace(out, x1, y1, x2, y2, strength)
            else:
                blur_roi_gaussian_inplace(out, x1, y1, x2, y2, strength)
    return out


def bgr_to_qpixmap(img_bgr: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    qimg = QImage(img_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def read_yaml(dataset_dir: Path) -> Optional[dict]:
    if yaml is None:
        return None
    p = dataset_dir / "data.yaml"
    if not p.exists():
        return None
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_class_names(dataset_dir: Path) -> Optional[List[str]]:
    d = read_yaml(dataset_dir)
    if not d:
        return None
    names = d.get("names")
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return None


# --------------------------- Dataset index ---------------------------

class DatasetIndex:
    """
    Build pairs per split using data.yaml split paths (relative-only).
    - Split path points to IMAGES directory.
    - Labels inferred as images_dir.parent / "labels".
    - Output split name uses split_root_name (folder containing images/labels), so val->valid handled naturally.
    """
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir.resolve()
        self.yaml_path = self.dataset_dir / "data.yaml"

        self.split_specs: Dict[str, SplitSpec] = {}                # key_name -> spec
        self.pairs_by_key: Dict[str, List[Tuple[Path, Path]]] = {} # key_name -> pairs
        self.label_classes_cache: Dict[Path, Set[int]] = {}
        self.max_class_id: int = -1

        self.load_messages: List[str] = []

    def build_from_yaml(self) -> Tuple[bool, List[str]]:
        self.split_specs = {}
        self.pairs_by_key = {}
        self.label_classes_cache = {}
        self.max_class_id = -1
        self.load_messages = []

        d = read_yaml(self.dataset_dir)
        if not d:
            return (False, ["data.yaml tidak ditemukan atau gagal dibaca. Pastikan pyyaml terinstall dan YAML valid."])

        self.load_messages.append(f"[INFO] dataset_dir = {self.dataset_dir}")
        self.load_messages.append(f"[INFO] yaml_path   = {self.yaml_path}")

        # only keys present in yaml will appear in UI
        for key_name in ["train", "val", "test"]:
            if key_name not in d:
                continue

            raw = str(d.get(key_name)).strip()
            if not raw:
                self.load_messages.append(f"[ERROR] data.yaml key '{key_name}' kosong.")
                continue

            if is_probably_absolute(raw):
                self.load_messages.append(
                    f"[ERROR] Path '{key_name}' harus RELATIVE. Ditemukan absolute: {raw}"
                )
                continue

            # IMPORTANT FIX: anchor to user-selected dataset_dir (NOT cwd)
            images_dir = (self.dataset_dir / raw).resolve()
            labels_dir = (images_dir.parent / "labels").resolve()

            # split root folder name: parent folder that contains images + labels
            split_root_name = images_dir.parent.name  # e.g., "train", "valid", "test"

            self.load_messages.append(f"[INFO] split {key_name}: raw='{raw}'")
            self.load_messages.append(f"[INFO] split {key_name}: images_dir={images_dir}")
            self.load_messages.append(f"[INFO] split {key_name}: labels_dir={labels_dir}")
            self.load_messages.append(f"[INFO] split {key_name}: split_root_name='{split_root_name}'")

            spec = SplitSpec(
                key_name=key_name,
                images_dir=images_dir,
                labels_dir=labels_dir,
                split_root_name=split_root_name
            )
            self.split_specs[key_name] = spec

            pairs = self._scan_pairs(images_dir, labels_dir)
            self.pairs_by_key[key_name] = pairs
            self.load_messages.append(f"[INFO] split {key_name}: found_images={len(pairs)}")

        if not self.split_specs:
            return (True, self.load_messages + ["[WARN] data.yaml tidak punya key train/val/test (atau semuanya invalid)."])

        # build cache and max class id
        for key_name, pairs in self.pairs_by_key.items():
            for _, lbl in pairs:
                cls_set = self.get_label_classes(lbl)
                if cls_set:
                    self.max_class_id = max(self.max_class_id, max(cls_set))

        return (True, self.load_messages)

    def _scan_pairs(self, images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
        pairs: List[Tuple[Path, Path]] = []
        if not images_dir.exists():
            return pairs
        for p in images_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                rel = p.relative_to(images_dir)
                lbl = (labels_dir / rel).with_suffix(".txt")
                pairs.append((p, lbl))
        pairs.sort(key=lambda x: str(x[0]))
        return pairs

    def get_label_classes(self, label_path: Path) -> Set[int]:
        label_path = label_path.resolve()
        if label_path in self.label_classes_cache:
            return self.label_classes_cache[label_path]

        s: Set[int] = set()
        if label_path.exists():
            txt = label_path.read_text(encoding="utf-8").strip()
            if txt:
                for line in txt.splitlines():
                    parts = line.split()
                    if len(parts) >= 1:
                        try:
                            cid = int(float(parts[0]))
                            s.add(cid)
                        except Exception:
                            pass

        self.label_classes_cache[label_path] = s
        return s


# --------------------------- Export worker ---------------------------

class ExportWorker(QThread):
    progress = pyqtSignal(int, int)         # current, total
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        index: DatasetIndex,
        out_dir: Path,
        keys_to_process: List[str],     # YAML keys selected: train/val/test
        blur_classes: Set[int],
        blur_mode: str,
        strength: int,
        overwrite: bool,
    ):
        super().__init__()
        self.index = index
        self.out_dir = out_dir
        self.keys_to_process = keys_to_process
        self.blur_classes = blur_classes
        self.blur_mode = blur_mode
        self.strength = int(strength)
        self.overwrite = overwrite
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            stats = {
                "keys_selected": list(self.keys_to_process),
                "keys_ok": [],
                "keys_error": [],   # list of (key, reason)
                "images_total": 0,
                "images_modified": 0,
                "labels_deleted": 0,
                "labels_written": 0,
                "labels_missing": 0,
                "annos_blurred": 0,
                "annos_kept": 0,
            }

            out_dir = self.out_dir.resolve()
            if out_dir.exists():
                if not self.overwrite:
                    raise FileExistsError(f"Output folder already exists: {out_dir}")
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Copy data.yaml (optional)
            src_yaml = self.index.yaml_path
            if src_yaml.exists():
                shutil.copy2(src_yaml, out_dir / "data.yaml")

            # Build workload (key, img_path, lbl_path)
            workload: List[Tuple[str, Path, Path]] = []

            for key in self.keys_to_process:
                spec = self.index.split_specs.get(key)
                if spec is None:
                    stats["keys_error"].append((key, "Key tidak ada / invalid di data.yaml."))
                    self.log.emit(f"[ERROR] Key '{key}' tidak terdaftar (cek data.yaml).")
                    continue

                if not spec.images_dir.exists():
                    stats["keys_error"].append((key, f"images dir tidak ditemukan: {spec.images_dir}"))
                    self.log.emit(f"[ERROR] Split '{key}' dipilih tapi folder images tidak ditemukan: {spec.images_dir}")
                    continue

                if not spec.labels_dir.exists():
                    self.log.emit(f"[WARN] Split '{key}': folder labels tidak ditemukan: {spec.labels_dir} (akan dianggap tanpa label)")

                pairs = self.index.pairs_by_key.get(key, [])
                if not pairs:
                    self.log.emit(f"[WARN] Split '{key}': tidak ada gambar ditemukan di {spec.images_dir}")

                for img_path, lbl_path in pairs:
                    workload.append((key, img_path, lbl_path))

                stats["keys_ok"].append(key)

            total = len(workload)
            if total == 0:
                self.log.emit("[ERROR] Tidak ada data yang bisa diproses dari split yang dipilih.")
                self.finished_ok.emit(stats)
                return

            for i, (key, img_path, lbl_path) in enumerate(workload, start=1):
                if self._stop:
                    self.log.emit("Dihentikan user.")
                    break

                spec = self.index.split_specs[key]

                stats["images_total"] += 1

                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    self.log.emit(f"[SKIP] Gagal baca image: {img_path}")
                    self.progress.emit(i, total)
                    continue

                annos = parse_yolo_bbox_label(lbl_path)
                if not lbl_path.exists():
                    stats["labels_missing"] += 1

                H, W = img.shape[:2]
                kept: List[BBoxAnno] = []
                modified = False

                for a in annos:
                    if a.cls_id in self.blur_classes:
                        x1, y1, x2, y2 = norm_bbox_to_xyxy(a, W, H)
                        if self.blur_mode == "Mosaic":
                            blur_roi_mosaic_inplace(img, x1, y1, x2, y2, self.strength)
                        else:
                            blur_roi_gaussian_inplace(img, x1, y1, x2, y2, self.strength)
                        stats["annos_blurred"] += 1
                        modified = True
                    else:
                        kept.append(a)
                        stats["annos_kept"] += 1

                # Output follows INPUT split root folder name
                # Example: key 'val' may map to split_root_name 'valid'
                split_out = spec.split_root_name

                rel_img = img_path.resolve().relative_to(spec.images_dir)
                # If labels dir doesn't exist, we still decide output label name based on rel_img
                if spec.labels_dir.exists():
                    rel_lbl = lbl_path.resolve().relative_to(spec.labels_dir)
                else:
                    rel_lbl = rel_img.with_suffix(".txt")

                out_img = out_dir / split_out / "images" / rel_img
                out_lbl = out_dir / split_out / "labels" / rel_lbl

                out_img.parent.mkdir(parents=True, exist_ok=True)
                out_lbl.parent.mkdir(parents=True, exist_ok=True)

                ok = cv2.imwrite(str(out_img), img)
                if not ok:
                    self.log.emit(f"[SKIP] Gagal tulis image: {out_img}")
                    self.progress.emit(i, total)
                    continue

                if modified:
                    stats["images_modified"] += 1

                # Write or delete label
                if kept:
                    lines = [f"{a.cls_id} {a.x:.6f} {a.y:.6f} {a.w:.6f} {a.h:.6f}" for a in kept]
                    out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    stats["labels_written"] += 1
                else:
                    if out_lbl.exists():
                        out_lbl.unlink()
                    if annos:
                        stats["labels_deleted"] += 1

                if i % 50 == 0:
                    self.log.emit(f"Progress {i}/{total}")

                self.progress.emit(i, total)

            self.finished_ok.emit(stats)

        except Exception as e:
            self.failed.emit(str(e))


# --------------------------- Main UI ---------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Class Blur Tool (bbox-only) v2 (fixed)")

        self.dataset_dir: Optional[Path] = None
        self.index: Optional[DatasetIndex] = None

        self.current_preview_key: Optional[str] = None  # YAML key for preview: train/val/test
        self.filtered_pairs: List[Tuple[Path, Path]] = []
        self.current_idx: int = 0

        self.worker: Optional[ExportWorker] = None

        self._build_ui()

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)

        row1 = QHBoxLayout()
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText("Pilih folder dataset (yang berisi data.yaml)")
        btn_dataset = QPushButton("Browse Dataset")
        btn_dataset.clicked.connect(self.on_browse_dataset)

        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Output folder dataset baru")
        btn_out = QPushButton("Browse Output")
        btn_out.clicked.connect(self.on_browse_output)

        row1.addWidget(self.dataset_edit, 3)
        row1.addWidget(btn_dataset, 1)
        row1.addWidget(self.out_edit, 3)
        row1.addWidget(btn_out, 1)
        layout.addLayout(row1)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_l = QVBoxLayout(left)

        # Process split checkboxes (keys from data.yaml)
        proc_split_box = QGroupBox("Splits to process (from data.yaml)")
        proc_split_l = QVBoxLayout(proc_split_box)
        self.split_process_list = QListWidget()
        self.proc_split_hint = QLabel("Load dataset dulu.")
        self.proc_split_hint.setWordWrap(True)
        proc_split_l.addWidget(self.proc_split_hint)
        proc_split_l.addWidget(self.split_process_list)
        left_l.addWidget(proc_split_box)

        # Preview browsing key selector
        browse_box = QGroupBox("Preview browsing")
        browse_l = QVBoxLayout(browse_box)

        browse_row = QHBoxLayout()
        self.split_combo = QComboBox()
        self.split_combo.currentTextChanged.connect(self.on_preview_key_changed)

        self.filter_checkbox = QCheckBox("Only images containing selected classes")
        self.filter_checkbox.setChecked(True)
        self.filter_checkbox.stateChanged.connect(lambda _: self.rebuild_filtered_list())

        browse_row.addWidget(QLabel("Split key:"))
        browse_row.addWidget(self.split_combo)
        browse_l.addLayout(browse_row)
        browse_l.addWidget(self.filter_checkbox)
        left_l.addWidget(browse_box)

        # Class list
        class_box = QGroupBox("Classes to blur")
        class_l = QVBoxLayout(class_box)
        self.class_list = QListWidget()
        self.class_list.itemChanged.connect(self.on_class_selection_changed)
        class_l.addWidget(self.class_list)
        left_l.addWidget(class_box, 2)

        # Blur settings
        blur_box = QGroupBox("Blur settings")
        blur_l = QVBoxLayout(blur_box)

        mode_row = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Gaussian", "Mosaic"])
        self.mode_combo.currentTextChanged.connect(lambda _: self.update_preview())
        mode_row.addWidget(QLabel("Mode:"))
        mode_row.addWidget(self.mode_combo)
        blur_l.addLayout(mode_row)

        strength_row = QHBoxLayout()
        self.strength_slider = QSlider(Qt.Horizontal)
        self.strength_slider.setMinimum(1)
        self.strength_slider.setMaximum(100)
        self.strength_slider.setValue(30)
        self.strength_slider.valueChanged.connect(self.on_strength_changed)

        self.strength_spin = QSpinBox()
        self.strength_spin.setMinimum(1)
        self.strength_spin.setMaximum(100)
        self.strength_spin.setValue(30)
        self.strength_spin.valueChanged.connect(self.on_strength_spin_changed)

        self.strength_label = QLabel("Strength (1–100)")
        strength_row.addWidget(self.strength_label)
        strength_row.addWidget(self.strength_slider, 3)
        strength_row.addWidget(self.strength_spin, 1)
        blur_l.addLayout(strength_row)

        self.strength_hint = QLabel("Gaussian: makin besar = makin blur (kernel sampai 201). Mosaic: scale percent (kotak-kotak).")
        self.strength_hint.setWordWrap(True)
        blur_l.addWidget(self.strength_hint)

        left_l.addWidget(blur_box)

        # Nav
        nav_row = QHBoxLayout()
        self.btn_prev = QPushButton("Prev")
        self.btn_next = QPushButton("Next")
        self.btn_prev.clicked.connect(self.on_prev)
        self.btn_next.clicked.connect(self.on_next)

        self.info_label = QLabel("0/0")
        self.info_label.setAlignment(Qt.AlignCenter)

        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        left_l.addLayout(nav_row)
        left_l.addWidget(self.info_label)

        # Process
        proc_row = QHBoxLayout()
        self.btn_process = QPushButton("Process Export")
        self.btn_process.clicked.connect(self.on_process)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_stop.setEnabled(False)

        self.progress = QProgressBar()
        self.progress.setValue(0)

        proc_row.addWidget(self.btn_process)
        proc_row.addWidget(self.btn_stop)
        left_l.addLayout(proc_row)
        left_l.addWidget(self.progress)

        # Log
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        left_l.addWidget(self.log, 1)

        # Right preview
        right = QWidget()
        right_l = QVBoxLayout(right)

        self.preview_label = QLabel("Preview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setStyleSheet("border: 1px solid #666;")
        right_l.addWidget(self.preview_label, 5)

        self.preview_meta = QLabel("")
        self.preview_meta.setAlignment(Qt.AlignLeft)
        self.preview_meta.setWordWrap(True)
        right_l.addWidget(self.preview_meta)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([460, 820])

        layout.addWidget(splitter)
        self.setCentralWidget(root)

        self._set_controls_enabled(False)

    def _set_controls_enabled(self, enabled: bool):
        self.split_process_list.setEnabled(enabled)
        self.split_combo.setEnabled(enabled)
        self.filter_checkbox.setEnabled(enabled)
        self.class_list.setEnabled(enabled)
        self.mode_combo.setEnabled(enabled)
        self.strength_slider.setEnabled(enabled)
        self.strength_spin.setEnabled(enabled)
        self.btn_prev.setEnabled(enabled)
        self.btn_next.setEnabled(enabled)
        self.btn_process.setEnabled(enabled)

    def log_line(self, s: str):
        self.log.append(s)

    def on_browse_dataset(self):
        d = QFileDialog.getExistingDirectory(self, "Select YOLO dataset folder (contains data.yaml)")
        if not d:
            return
        self.dataset_dir = Path(d)
        self.dataset_edit.setText(str(self.dataset_dir))
        self.load_dataset()

    def on_browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder (will be overwritten if you agree)")
        if not d:
            return
        self.out_edit.setText(d)

    def load_dataset(self):
        if not self.dataset_dir:
            return

        if not (self.dataset_dir / "data.yaml").exists():
            QMessageBox.warning(self, "Missing data.yaml", "Folder ini tidak punya data.yaml.")
            return

        self.index = DatasetIndex(self.dataset_dir)
        ok, msgs = self.index.build_from_yaml()

        self.log.clear()
        self.log_line(f"Loaded dataset: {self.dataset_dir}")
        for m in msgs:
            self.log_line(m)

        if not ok:
            QMessageBox.critical(self, "Failed", "data.yaml gagal dibaca. Cek file dan format YAML.")
            self._set_controls_enabled(False)
            return

        # Process split checklist: only keys present in yaml
        self.split_process_list.blockSignals(True)
        self.split_process_list.clear()

        keys = list(self.index.split_specs.keys())
        if not keys:
            self.proc_split_hint.setText("data.yaml tidak punya key train/val/test yang valid. Tidak ada split untuk diproses.")
        else:
            self.proc_split_hint.setText("Centang split (key) yang ingin diproses. Kalau folder split gak ada, akan dilog error tapi split lain tetap jalan.")

        for key in ["train", "val", "test"]:
            if key in self.index.split_specs:
                item = QListWidgetItem(key)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if key == "train" else Qt.Unchecked)
                self.split_process_list.addItem(item)

        self.split_process_list.blockSignals(False)

        # Preview combo: keys available
        self.split_combo.blockSignals(True)
        self.split_combo.clear()
        for key in ["train", "val", "test"]:
            if key in self.index.split_specs:
                self.split_combo.addItem(key)
        self.split_combo.blockSignals(False)

        if self.split_combo.count() > 0:
            self.current_preview_key = self.split_combo.currentText()
        else:
            self.current_preview_key = None

        # Classes with names
        names = read_class_names(self.dataset_dir)
        if names is None:
            max_id = self.index.max_class_id if self.index.max_class_id >= 0 else 9
            names = [f"class {i}" for i in range(max_id + 1)]

        self.class_list.blockSignals(True)
        self.class_list.clear()
        for i, nm in enumerate(names):
            item = QListWidgetItem(f"{i}: {nm}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.class_list.addItem(item)
        self.class_list.blockSignals(False)

        self._set_controls_enabled(True)
        self.rebuild_filtered_list()

    def get_selected_classes(self) -> Set[int]:
        sel: Set[int] = set()
        for i in range(self.class_list.count()):
            it = self.class_list.item(i)
            if it.checkState() == Qt.Checked:
                sel.add(i)
        return sel

    def get_selected_keys_to_process(self) -> List[str]:
        keys: List[str] = []
        for i in range(self.split_process_list.count()):
            it = self.split_process_list.item(i)
            if it.checkState() == Qt.Checked:
                keys.append(it.text())
        return keys

    def on_preview_key_changed(self, key: str):
        self.current_preview_key = key
        self.rebuild_filtered_list()

    def on_class_selection_changed(self, _item: QListWidgetItem):
        if self.filter_checkbox.isChecked():
            self.rebuild_filtered_list()
        else:
            self.update_preview()

    def on_strength_changed(self, v: int):
        self.strength_spin.blockSignals(True)
        self.strength_spin.setValue(v)
        self.strength_spin.blockSignals(False)
        self.update_preview()

    def on_strength_spin_changed(self, v: int):
        self.strength_slider.blockSignals(True)
        self.strength_slider.setValue(v)
        self.strength_slider.blockSignals(False)
        self.update_preview()

    def rebuild_filtered_list(self):
        if not self.index or not self.current_preview_key:
            self.filtered_pairs = []
            self.current_idx = 0
            self.update_preview()
            return

        pairs = self.index.pairs_by_key.get(self.current_preview_key, [])
        selected = self.get_selected_classes()

        if self.filter_checkbox.isChecked() and selected:
            filtered = []
            for img, lbl in pairs:
                cls_set = self.index.get_label_classes(lbl)
                if cls_set.intersection(selected):
                    filtered.append((img, lbl))
            self.filtered_pairs = filtered
        else:
            self.filtered_pairs = list(pairs)

        self.current_idx = 0
        self.update_preview()

    def on_prev(self):
        if not self.filtered_pairs:
            return
        self.current_idx = max(0, self.current_idx - 1)
        self.update_preview()

    def on_next(self):
        if not self.filtered_pairs:
            return
        self.current_idx = min(len(self.filtered_pairs) - 1, self.current_idx + 1)
        self.update_preview()

    def update_preview(self):
        if not self.index or not self.current_preview_key:
            self.preview_label.setText("Load dataset dulu.")
            self.preview_meta.setText("")
            self.info_label.setText("0/0")
            return

        if not self.filtered_pairs:
            self.preview_label.setText("No items (cek split key / filter / selected classes).")
            self.preview_meta.setText("")
            self.info_label.setText("0/0")
            return

        img_path, lbl_path = self.filtered_pairs[self.current_idx]
        selected = self.get_selected_classes()
        mode = self.mode_combo.currentText()
        strength = int(self.strength_spin.value())

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            self.preview_label.setText(f"Gagal baca: {img_path}")
            return

        annos = parse_yolo_bbox_label(lbl_path)
        img_blur = apply_blur_preview(img, annos, selected, mode, strength)
        img_show = overlay_boxes(img_blur, annos, selected)

        pix = bgr_to_qpixmap(img_show, self.preview_label.width() - 10, self.preview_label.height() - 10)
        self.preview_label.setPixmap(pix)

        self.info_label.setText(f"{self.current_idx + 1}/{len(self.filtered_pairs)}")

        if mode == "Gaussian":
            k = ensure_odd(2 * max(1, min(100, strength)) + 1)
            strength_desc = f"Gaussian strength={strength} (kernel={k})"
        else:
            strength_desc = f"Mosaic scale={strength}%"

        spec = self.index.split_specs[self.current_preview_key]
        self.preview_meta.setText(
            f"Preview key: {self.current_preview_key}  (maps to folder '{spec.split_root_name}')\n"
            f"Image: {img_path}\n"
            f"Label: {lbl_path}\n"
            f"Annos: {len(annos)} | Selected classes: {sorted(selected)}\n"
            f"Mode: {strength_desc}"
        )

    def on_process(self):
        if not self.index or not self.dataset_dir:
            return

        keys = self.get_selected_keys_to_process()
        if not keys:
            QMessageBox.warning(self, "Split required", "Anda harus memilih split yang akan diproses.")
            return

        out_text = self.out_edit.text().strip()
        if not out_text:
            QMessageBox.warning(self, "Output missing", "Pilih output folder dulu.")
            return

        blur_classes = self.get_selected_classes()
        if not blur_classes:
            QMessageBox.warning(self, "No classes selected", "Centang class yang mau diblur dulu.")
            return

        out_dir = Path(out_text)
        overwrite = False
        if out_dir.exists():
            res = QMessageBox.question(
                self, "Overwrite?",
                "Output folder sudah ada.\nOverwrite (hapus dan buat ulang)?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res != QMessageBox.Yes:
                return
            overwrite = True

        mode = self.mode_combo.currentText()
        strength = int(self.strength_spin.value())

        self.progress.setValue(0)
        self.btn_stop.setEnabled(True)
        self.btn_process.setEnabled(False)
        self._set_controls_enabled(False)

        self.worker = ExportWorker(
            index=self.index,
            out_dir=out_dir,
            keys_to_process=keys,
            blur_classes=blur_classes,
            blur_mode=mode,
            strength=strength,
            overwrite=overwrite,
        )
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.log.connect(self.log_line)
        self.worker.finished_ok.connect(self.on_worker_done)
        self.worker.failed.connect(self.on_worker_failed)
        self.worker.start()

        self.log_line(f"Export started -> {out_dir}")
        self.log_line(f"Keys: {keys}")
        self.log_line(f"Blur classes: {sorted(blur_classes)} | Mode={mode} | Strength={strength}")

    def on_stop(self):
        if self.worker:
            self.worker.stop()
            self.log_line("Stop requested...")

    def on_worker_progress(self, cur: int, total: int):
        if total <= 0:
            return
        self.progress.setValue(int(cur * 100 / total))

    def on_worker_done(self, stats: dict):
        self.btn_stop.setEnabled(False)
        self.btn_process.setEnabled(True)
        self._set_controls_enabled(True)
        self.progress.setValue(100)

        self.log_line("DONE.")
        self.log_line(str(stats))

        ok_k = stats.get("keys_ok", [])
        err_k = stats.get("keys_error", [])
        msg = f"Selesai.\n\nOK keys: {ok_k}\nError keys: {err_k}\n\nStats:\n{stats}"
        QMessageBox.information(self, "Done", msg)

    def on_worker_failed(self, err: str):
        self.btn_stop.setEnabled(False)
        self.btn_process.setEnabled(True)
        self._set_controls_enabled(True)
        self.log_line(f"[ERROR] {err}")
        QMessageBox.critical(self, "Error", err)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1400, 780)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()