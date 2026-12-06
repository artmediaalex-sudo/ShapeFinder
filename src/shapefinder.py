import os
import sys
import json
import sqlite3
import math
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QRect, QPoint, QTimer, QElapsedTimer, QRectF
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QLinearGradient, QBrush, QImage
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QListWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QProgressBar, QSlider, QGroupBox,
    QAbstractItemView, QDialog, QDialogButtonBox
)

APP_NAME = "ShapeFinder"
APP_VERSION = "0.2.6"
INDEX_ALGORITHM_VERSION = "3"
EXTENSIONS = {".jpg", ".jpeg", ".png"}
DATA_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / APP_NAME
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "shapefinder_index.sqlite3"


def read_color_image(path):
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return img[:, :, :3].copy()


def read_image(path):
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha +
               255.0 * (1.0 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def extract_contours(path, min_area_ratio=0.0007):
    gray = read_image(path)
    if gray is None:
        return []
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate((binary[0], binary[-1],
                             binary[:, 0], binary[:, -1]))
    foreground = cv2.bitwise_not(binary) if np.mean(border) > 127 else binary
    kernel_size = max(3, int(round(min(h, w) * 0.002)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, kernel, iterations=1
    )
    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    min_area = max(35.0, h * w * min_area_ratio)
    result = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= h * w * 0.97:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(
                contour, max(1.0, perimeter * 0.0015), True
            )
            # Keep the proven simplified contour for complex silhouettes.
            # Use the original contour for simple polygons with fewer corners.
            if len(approx) >= 5:
                result.append(approx)
            elif len(approx) >= 3:
                result.append(contour)
    return result


def contour_fourier_descriptor(contour, samples=128, harmonics=32):
    """Rotation-, scale-, translation- and start-point-invariant outline descriptor."""
    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    # Remove consecutive duplicate points before arc-length resampling.
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(np.diff(points, axis=0) != 0, axis=1)
    points = points[keep]
    if len(points) < 3:
        return None

    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    perimeter = float(lengths.sum())
    if perimeter <= 1e-8:
        return None

    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.linspace(0.0, perimeter, samples, endpoint=False)
    x = np.interp(targets, cumulative, closed[:, 0])
    y = np.interp(targets, cumulative, closed[:, 1])
    z = (x - x.mean()) + 1j * (y - y.mean())

    scale = float(np.sqrt(np.mean(np.abs(z) ** 2)))
    if scale <= 1e-8:
        return None
    z /= scale

    spectrum = np.fft.fft(z) / samples
    # Keep low-frequency outline structure; omit DC (translation).
    descriptor = np.abs(spectrum[1:harmonics + 1])
    norm = float(np.linalg.norm(descriptor))
    if norm <= 1e-8:
        return None
    return descriptor / norm


def shape_score(query, candidate):
    q_desc = contour_fourier_descriptor(query)
    c_desc = contour_fourier_descriptor(candidate)
    if q_desc is None or c_desc is None:
        return 0.0

    # Fourier magnitudes compare the whole outer silhouette and are invariant
    # to rotation, scale, translation and the contour's starting point.
    outline_distance = float(np.mean(np.abs(q_desc - c_desc)))

    hu_distance = float(cv2.matchShapes(
        query, candidate, cv2.CONTOURS_MATCH_I1, 0.0
    ))
    if not math.isfinite(hu_distance):
        return 0.0

    # Compare bounding dimensions as well as outline geometry.
    # Sorting sides makes the size check independent of rotation.
    q_rect = cv2.minAreaRect(query)
    c_rect = cv2.minAreaRect(candidate)
    q_dims = sorted([max(1.0, float(q_rect[1][0])),
                     max(1.0, float(q_rect[1][1]))])
    c_dims = sorted([max(1.0, float(c_rect[1][0])),
                     max(1.0, float(c_rect[1][1]))])
    size_distance = 0.5 * (
        abs(math.log(c_dims[0] / q_dims[0])) +
        abs(math.log(c_dims[1] / q_dims[1]))
    )
    outline_distance_total = (32.0 * outline_distance +
                              0.12 * math.log1p(max(0.0, hu_distance) * 10.0))
    combined_distance = outline_distance_total + 0.65 * size_distance
    score = 100.0 * math.exp(-combined_distance)
    return max(0.0, min(100.0, score))


def pack_contour(contour):
    return contour.reshape(-1, 2).tolist()


def unpack_contour(points):
    return np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)


def index_one_file(item):
    path, size, mtime = item
    try:
        contours = extract_contours(path)
        payload = json.dumps(
            [pack_contour(c) for c in contours],
            separators=(",", ":")
        )
        return (str(path), size, mtime, payload, None)
    except (OSError, cv2.error, ValueError) as exc:
        return (str(path), size, mtime, None, str(exc))


class IndexWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(int, int)
    error = Signal(str)

    def __init__(self, folders):
        super().__init__()
        self.folders = folders

    def run(self):
        try:
            from concurrent.futures import ThreadPoolExecutor
            workers = max(2, min(8, os.cpu_count() or 4))
            cv2.setNumThreads(1)

            with sqlite3.connect(DB_PATH) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS images(
                    path TEXT PRIMARY KEY, size INTEGER, mtime REAL,
                    contours TEXT, indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
                )""")
                db.execute("""CREATE TABLE IF NOT EXISTS app_settings(
                    key TEXT PRIMARY KEY, value TEXT
                )""")
                row = db.execute(
                    "SELECT value FROM app_settings WHERE key='index_algorithm'"
                ).fetchone()
                rebuild_required = not row or row[0] != INDEX_ALGORITHM_VERSION
                db.execute(
                    "INSERT OR REPLACE INTO app_settings(key,value) VALUES(?,?)",
                    ("index_algorithm", INDEX_ALGORITHM_VERSION)
                )

                files = []
                for folder in self.folders:
                    for base, _, names in os.walk(folder):
                        for name in names:
                            path = Path(base) / name
                            if path.suffix.lower() in EXTENSIONS:
                                files.append(path)

                # Read existing metadata once instead of querying SQLite per file.
                existing = {} if rebuild_required else {
                    row[0]: (row[1], row[2])
                    for row in db.execute("SELECT path,size,mtime FROM images")
                }

                changed = []
                skipped = 0
                for path in files:
                    try:
                        stat = path.stat()
                        key = str(path)
                        previous = existing.get(key)
                        if previous and previous[0] == stat.st_size and abs(
                            previous[1] - stat.st_mtime
                        ) < 0.001:
                            skipped += 1
                        else:
                            changed.append((path, stat.st_size, stat.st_mtime))
                    except OSError:
                        continue

                total = len(files)
                indexed = 0
                processed = skipped
                batch = []

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for result in pool.map(index_one_file, changed):
                        path, size, mtime, payload, error = result
                        processed += 1
                        if payload is not None:
                            batch.append((
                                path, size, mtime, payload
                            ))
                            indexed += 1

                        if len(batch) >= 100:
                            db.executemany(
                                """INSERT OR REPLACE INTO images
                                (path,size,mtime,contours,indexed_at)
                                VALUES(?,?,?,?,CURRENT_TIMESTAMP)""",
                                batch
                            )
                            db.commit()
                            batch.clear()

                        if processed % 10 == 0 or processed == total:
                            self.progress.emit(
                                processed, total, Path(path).name
                            )

                if batch:
                    db.executemany(
                        """INSERT OR REPLACE INTO images
                        (path,size,mtime,contours,indexed_at)
                        VALUES(?,?,?,?,CURRENT_TIMESTAMP)""",
                        batch
                    )
                db.commit()

            self.done.emit(indexed, skipped)
        except Exception as exc:
            self.error.emit(str(exc))


class SearchWorker(QThread):
    progress = Signal(int, int)
    done = Signal(list)
    error = Signal(str)

    def __init__(self, sample, threshold):
        super().__init__()
        self.sample = sample
        self.threshold = threshold

    def run(self):
        try:
            sample_contours = extract_contours(self.sample, 0.0001)
            if not sample_contours:
                self.error.emit("Не удалось выделить контур образца.")
                return
            query = max(sample_contours, key=cv2.contourArea)
            with sqlite3.connect(DB_PATH) as db:
                rows = db.execute(
                    "SELECT path,contours FROM images"
                ).fetchall()
            hits = []
            total = len(rows)
            for number, (path, raw) in enumerate(rows, 1):
                matched = []
                best = 0.0
                for points in json.loads(raw or "[]"):
                    try:
                        candidate = unpack_contour(points)
                        score = shape_score(query, candidate)
                        best = max(best, score)
                        if score >= self.threshold:
                            matched.append((points, score))
                    except (ValueError, cv2.error):
                        continue
                if matched:
                    matched.sort(key=lambda item: item[1], reverse=True)
                    hits.append((path, best, matched))
                if number % 20 == 0 or number == total:
                    self.progress.emit(number, total)
            hits.sort(key=lambda item: item[1], reverse=True)
            self.done.emit(hits)
        except Exception as exc:
            self.error.emit(str(exc))


class RoiImageLabel(QLabel):
    """Freehand lasso selection: trace any silhouette with the mouse."""
    def __init__(self, pixmap, parent=None):
        super().__init__(parent)
        self.original_pixmap = pixmap
        self.points = []
        self.drawing = False
        self.setAlignment(Qt.AlignCenter)
        scaled = pixmap.scaled(1100, 680, Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
        self.setPixmap(scaled)
        self.setFixedSize(scaled.size())
        self.setCursor(Qt.CrossCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.points = [event.position().toPoint()]
            self.drawing = True
            self.update()

    def mouseMoveEvent(self, event):
        if self.drawing:
            point = event.position().toPoint()
            if not self.points or (point - self.points[-1]).manhattanLength() >= 2:
                self.points.append(point)
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing:
            point = event.position().toPoint()
            if not self.points or point != self.points[-1]:
                self.points.append(point)
            self.drawing = False
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if len(self.points) >= 2:
            painter = QPainter(self)
            pen = QPen(QColor("#C5F36B"), 3)
            painter.setPen(pen)
            for first, second in zip(self.points, self.points[1:]):
                painter.drawLine(first, second)
            if not self.drawing and len(self.points) > 2:
                painter.drawLine(self.points[-1], self.points[0])
            painter.end()

    def selected_original_points(self):
        if len(self.points) < 3:
            return None
        pix = self.pixmap()
        sx = self.original_pixmap.width() / pix.width()
        sy = self.original_pixmap.height() / pix.height()
        coords = []
        for point in self.points:
            x = max(0, min(self.original_pixmap.width() - 1,
                           int(round(point.x() * sx))))
            y = max(0, min(self.original_pixmap.height() - 1,
                           int(round(point.y() * sy))))
            coords.append([x, y])
        return np.asarray(coords, dtype=np.int32)

    def selected_crop(self, source_image):
        polygon = self.selected_original_points()
        if polygon is None:
            return None
        mask = np.zeros(source_image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        x, y, width, height = cv2.boundingRect(polygon)
        if width < 5 or height < 5:
            return None
        crop = source_image[y:y + height, x:x + width].copy()
        crop_mask = mask[y:y + height, x:x + width]
        crop[crop_mask == 0] = 255
        return crop

class RoiSelectionDialog(QDialog):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"ShapeFinder {APP_VERSION} - Выделение формы на листе")
        self.setWindowFlags(
            Qt.Dialog | Qt.WindowTitleHint | Qt.WindowSystemMenuHint |
            Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        self.setWindowModality(Qt.ApplicationModal)
        self.resize(1150, 780)
        self.image = image
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w, channels = rgb.shape
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QScrollArea
        qimage = QImage(rgb.data, w, h, channels * w,
                        QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)
        if pixmap.isNull():
            raise RuntimeError("Qt не смог подготовить изображение для просмотра.")
        self.image_label = RoiImageLabel(pixmap)

        layout = QVBoxLayout(self)
        instruction = QLabel(
            "Зажми левую кнопку мыши и обведи контур детали любой формы. "
            "Можно вести линию по изгибам; затем нажми «Использовать выделение»."
        )
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        scroll = QScrollArea(self)
        scroll.setObjectName("roiScrollArea")
        scroll.setWidget(self.image_label)
        scroll.setWidgetResizable(False)
        scroll.setMinimumSize(800, 500)
        layout.addWidget(scroll, 1)

        buttons = QDialogButtonBox()
        self.accept_button = buttons.addButton(
            "Использовать выделение", QDialogButtonBox.AcceptRole
        )
        self.cancel_button = buttons.addButton(
            "Отмена", QDialogButtonBox.RejectRole
        )
        self.accept_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        layout.addWidget(buttons)

    def selected_crop(self):
        rect = self.image_label.selected_original_rect()
        if rect is None:
            return None
        x, y, width, height = rect
        return self.image[y:y + height, x:x + width]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"ShapeFinder {APP_VERSION} - LIME EDITION")
        self.resize(1700, 1050)
        self.folders = []
        self.sample = None
        self.worker = None
        self.search_hits = []

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        title = QLabel("SHAPEFINDER  |  LIME EDITION")
        title.setObjectName("appTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Поиск файлов JPG и PNG по внешнему силуэту детали"
        ))

        upper = QHBoxLayout()
        layout.addLayout(upper)
        folder_box = QGroupBox("Папки с изображениями")
        folder_layout = QVBoxLayout(folder_box)
        self.folder_list = QListWidget()
        folder_layout.addWidget(self.folder_list)
        buttons = QHBoxLayout()
        self.add_btn = QPushButton("Добавить папку")
        self.remove_btn = QPushButton("Удалить")
        buttons.addWidget(self.add_btn)
        buttons.addWidget(self.remove_btn)
        folder_layout.addLayout(buttons)
        self.index_btn = QPushButton("Построить / обновить базу")
        folder_layout.addWidget(self.index_btn)
        upper.addWidget(folder_box, 1)

        sample_box = QGroupBox("Форма для поиска")
        sample_layout = QVBoxLayout(sample_box)
        self.preview = QLabel("Образец не выбран")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(300, 230)
        self.preview.setStyleSheet("background:#eee;border:1px solid #bbb;")
        sample_layout.addWidget(self.preview, 1)
        buttons = QHBoxLayout()
        self.sample_btn = QPushButton("Загрузить отдельную форму")
        self.roi_btn = QPushButton("Выделить форму на листе")
        buttons.addWidget(self.sample_btn)
        buttons.addWidget(self.roi_btn)
        sample_layout.addLayout(buttons)
        upper.addWidget(sample_box, 1)

        controls = QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QLabel("Минимальная оценка совпадения контура:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(50, 100)
        self.slider.setValue(85)
        controls.addWidget(self.slider)
        self.slider_label = QLabel("85%")
        controls.addWidget(self.slider_label)
        self.search_btn = QPushButton("НАЙТИ ФАЙЛЫ")
        self.search_btn.setMinimumHeight(38)
        controls.addWidget(self.search_btn)
        self.slider.valueChanged.connect(
            lambda value: self.slider_label.setText(f"{value}%")
        )

        self.progress = QProgressBar()
        self.status = QLabel("Добавь папки и построй базу изображений.")
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        results_layout = QHBoxLayout()
        layout.addLayout(results_layout, 1)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Исходный файл", "Совпадение"])
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumWidth(390)
        results_layout.addWidget(self.table, 2)

        preview_box = QGroupBox("Предпросмотр найденных деталей")
        preview_layout = QVBoxLayout(preview_box)
        self.result_preview = QLabel("Выбери результат поиска")
        self.result_preview.setAlignment(Qt.AlignCenter)
        self.result_preview.setMinimumSize(840, 600)
        self.result_preview.setStyleSheet(
            "background:#090D0A;border:1px solid #536746;border-radius:8px;"
        )
        self.result_preview.setScaledContents(False)
        preview_layout.addWidget(self.result_preview, 1)
        self.preview_info = QLabel(
            "Совпадающие детали останутся в исходном цвете, фон будет затемнён"
        )
        self.preview_info.setWordWrap(True)
        preview_layout.addWidget(self.preview_info)
        results_layout.addWidget(preview_box, 6)

        footer = QLabel("Разработчик: Алексей Булавинцев  •  ShapeFinder")
        footer.setObjectName("developerCredit")
        footer.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(footer)

        self.add_btn.clicked.connect(self.add_folder)
        self.remove_btn.clicked.connect(self.remove_folder)
        self.index_btn.clicked.connect(self.start_index)
        self.sample_btn.clicked.connect(self.load_sample)
        self.roi_btn.clicked.connect(self.select_roi)
        self.search_btn.clicked.connect(self.start_search)
        self.table.cellClicked.connect(self.show_result_preview)
        self.table.cellDoubleClicked.connect(self.open_result)
        self.setStyleSheet("""
            QWidget { background-color: #111510; color: #EAF2E5; font-family: "Segoe UI"; font-size: 10pt; }
            QMainWindow { background-color: #0B0F0C; }
            QLabel { color: #EAF2E5; }
            QLabel#appTitle { color: #C5F36B; font-size: 27px; font-weight: 800; letter-spacing: 1px; padding: 3px 0; }
            QLabel#developerCredit { color: #9BAA91; font-size: 9pt; padding: 8px 4px 2px 4px; }
            QGroupBox { background-color: #171E17; color: #C5F36B; font-weight: 700; border: 1px solid #354331; border-radius: 12px; margin-top: 12px; padding: 12px; }
            QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 7px; color: #C5F36B; }
            QListWidget, QTableWidget, QProgressBar { background-color: #0D120E; color: #EAF2E5; border: 1px solid #354331; border-radius: 8px; gridline-color: #283328; selection-background-color: #354B24; selection-color: #FFFFFF; padding: 5px; }
            QHeaderView::section { background-color: #202A1E; color: #C5F36B; border: none; border-bottom: 1px solid #45583A; padding: 9px; font-weight: 700; }
            QPushButton { color: #10150D; background-color: #B9E85A; border: 1px solid #D5FF83; border-bottom: 4px solid #789B32; border-radius: 9px; padding: 10px 15px; font-weight: 700; min-height: 18px; }
            QPushButton:hover { background-color: #D0F77A; border-bottom-color: #91B943; }
            QPushButton:pressed { background-color: #9CCB43; border-bottom-width: 1px; padding-top: 12px; }
            QPushButton:disabled { color: #6F7868; background-color: #30392D; border: 1px solid #414B3D; }
            QSlider::groove:horizontal { height: 8px; background: #303A2D; border-radius: 4px; }
            QSlider::sub-page:horizontal { background: #B9E85A; border-radius: 4px; }
            QSlider::handle:horizontal { background: #D5FF83; border: 2px solid #789B32; width: 18px; height: 18px; margin: -7px 0; border-radius: 9px; }
            QProgressBar { text-align: center; color: #EAF2E5; border: 1px solid #354331; padding: 2px; }
            QProgressBar::chunk { background-color: #A9D94D; border-radius: 5px; }
            QTableCornerButton::section { background-color: #202A1E; border: none; }
            QScrollBar:vertical { background: #111810; width: 12px; margin: 2px; }
            QScrollBar::handle:vertical { background: #536746; min-height: 25px; border-radius: 5px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)

    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Выбери папку")
        if path and path not in self.folders:
            self.folders.append(path)
            self.folder_list.addItem(path)

    def remove_folder(self):
        index = self.folder_list.currentRow()
        if index >= 0:
            self.folders.pop(index)
            self.folder_list.takeItem(index)

    def set_sample(self, path):
        self.sample = path
        pixmap = QPixmap(path)
        self.preview.setPixmap(pixmap.scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
        self.status.setText(f"Образец: {Path(path).name}")

    def load_sample(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбери образец", "", "Images (*.jpg *.jpeg *.png)"
        )
        if path:
            self.set_sample(path)

    def select_roi(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбери лист с деталями", "",
            "Images (*.jpg *.jpeg *.png)"
        )
        if not path:
            return
        image = read_image(path)
        if image is None:
            QMessageBox.warning(self, "Ошибка", "Не удалось открыть файл.")
            return
        try:
            dialog = RoiSelectionDialog(image, self)
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            QApplication.processEvents()
            if dialog.exec() != QDialog.Accepted:
                return
            crop = dialog.image_label.selected_crop(image)
        except Exception as exc:
            QMessageBox.critical(
                self, "Ошибка окна выделения",
                f"Не удалось открыть окно выделения фрагмента:\n{exc}"
            )
            return
        if crop is None:
            QMessageBox.information(
                self, "Нет выделения",
                "Сначала обведи контур детали мышью, удерживая левую кнопку."
            )
            return
        output = DATA_DIR / "sample_crop.png"
        ok, encoded = cv2.imencode(".png", crop)
        if not ok:
            QMessageBox.warning(self, "Ошибка", "Не удалось сохранить выделение.")
            return
        encoded.tofile(str(output))
        self.set_sample(str(output))

    def start_index(self):
        if not self.folders:
            QMessageBox.information(
                self, "Нет папок", "Добавь папки базы изображений."
            )
            return
        self.busy(True)
        self.worker = IndexWorker(self.folders)
        self.worker.progress.connect(self.index_progress)
        self.worker.done.connect(self.index_done)
        self.worker.error.connect(self.failed)
        self.worker.start()

    def index_progress(self, current, total, name):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(current)
        self.status.setText(f"Индексирование {current}/{total}: {name}")

    def index_done(self, indexed, skipped):
        self.busy(False)
        self.status.setText(
            f"База готова. Обработано: {indexed}; без изменений: {skipped}."
        )
        QMessageBox.information(
            self, "Готово",
            f"Индексирование завершено.\nОбработано: {indexed}\n"
            f"Пропущено: {skipped}"
        )

    def start_search(self):
        if not self.sample:
            QMessageBox.information(self, "Нет образца", "Загрузи форму.")
            return
        if not DB_PATH.exists():
            QMessageBox.information(
                self, "Нет базы", "Сначала построй базу изображений."
            )
            return
        self.busy(True)
        self.table.setRowCount(0)
        self.search_hits = []
        self.result_preview.setText("Выполняется поиск...")
        self.result_preview.setPixmap(QPixmap())
        self.preview_info.setText("Ожидай завершения поиска")
        self.worker = SearchWorker(self.sample, self.slider.value())
        self.worker.progress.connect(self.search_progress)
        self.worker.done.connect(self.search_done)
        self.worker.error.connect(self.failed)
        self.worker.start()

    def search_progress(self, current, total):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(current)
        self.status.setText(f"Поиск файлов: {current}/{total}")

    def search_done(self, hits):
        self.busy(False)
        self.search_hits = hits
        self.table.setRowCount(len(hits))
        for row, (path, score, matched) in enumerate(hits):
            self.table.setItem(row, 0, QTableWidgetItem(path))
            self.table.setItem(
                row, 1, QTableWidgetItem(f"{score:.1f}% ({len(matched)} шт.)")
            )
        if hits:
            self.table.selectRow(0)
            self.show_result_preview(0, 0)
        else:
            self.result_preview.setText("Подходящие детали не найдены")
            self.result_preview.setPixmap(QPixmap())
            self.preview_info.setText("Попробуй снизить порог совпадения")
        self.status.setText(f"Найдено файлов: {len(hits)}.")

    def show_result_preview(self, row, column=0):
        if row < 0 or row >= len(self.search_hits):
            return
        path, best_score, matched = self.search_hits[row]
        image = read_color_image(path)
        if image is None:
            self.result_preview.setText("Не удалось открыть изображение")
            self.result_preview.setPixmap(QPixmap())
            return

        # Совпавшие детали остаются в исходных цветах, всё остальное затемняется.
        dimmed = cv2.convertScaleAbs(image, alpha=0.30, beta=0)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for points, score in matched:
            contour = unpack_contour(points)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        dimmed[mask > 0] = image[mask > 0]

        rgb = cv2.cvtColor(dimmed, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        qimage = QImage(
            rgb.data, width, height, channels * width, QImage.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(qimage)
        self.result_preview.setPixmap(pixmap.scaled(
            self.result_preview.size(), Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))
        self.preview_info.setText(
            f"{Path(path).name}\nСовпадений на листе: {len(matched)}"
            f" • Лучшее совпадение: {best_score:.1f}%\n"
            "Найденные детали показаны в исходных цветах; остальные области затемнены."
        )

    def failed(self, message):
        self.busy(False)
        QMessageBox.critical(self, "Ошибка", message)
        self.status.setText("Операция завершилась с ошибкой.")

    def open_result(self, row, column):
        item = self.table.item(row, 0)
        if item and Path(item.text()).exists():
            os.startfile(item.text())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.sample:
            self.preview.setPixmap(QPixmap(self.sample).scaled(
                self.preview.size(), Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            ))
        current = self.table.currentRow()
        if current >= 0 and current < len(self.search_hits):
            self.show_result_preview(current, 0)

    def busy(self, value):
        for widget in (
            self.add_btn, self.remove_btn, self.index_btn,
            self.sample_btn, self.roi_btn, self.search_btn
        ):
            widget.setEnabled(not value)


class SplashScreen(QWidget):
    """Animated three-second LIME EDITION startup splash."""
    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint |
                         Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(570, 310)
        self.clock = QElapsedTimer()
        self.clock.start()
        self.animator = QTimer(self)
        self.animator.timeout.connect(self.update)
        self.animator.start(16)
        screen = QApplication.primaryScreen()
        if screen:
            self.move(screen.availableGeometry().center() - self.rect().center())

    def paintEvent(self, event):
        elapsed = self.clock.elapsed()
        fade = min(1.0, elapsed / 650.0)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bounds = self.rect().adjusted(3, 3, -3, -3)
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0, QColor("#182319"))
        gradient.setColorAt(1, QColor("#080D09"))
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(QColor("#B9E85A"), 2))
        painter.drawRoundedRect(bounds, 24, 24)

        # Stylized magnifier with a custom angular silhouette inside.
        painter.setOpacity(fade)
        painter.setPen(QPen(QColor("#C5F36B"), 8, Qt.SolidLine, Qt.RoundCap))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QRectF(65, 75, 105, 105))
        painter.drawLine(151, 161, 190, 200)
        painter.setPen(QPen(QColor("#E8FFB5"), 3, Qt.SolidLine, Qt.RoundCap,
                            Qt.RoundJoin))
        logo_points = [
            QPoint(91, 137), QPoint(109, 105), QPoint(129, 119),
            QPoint(143, 94), QPoint(151, 142), QPoint(122, 158),
            QPoint(91, 137)
        ]
        for first, second in zip(logo_points, logo_points[1:]):
            painter.drawLine(first, second)

        title_alpha = max(0.0, min(1.0, (elapsed - 220) / 500.0))
        painter.setOpacity(title_alpha)
        painter.setPen(QColor("#D7FF82"))
        title_font = QFont("Segoe UI", 29)
        title_font.setWeight(QFont.Bold)
        painter.setFont(title_font)
        painter.drawText(QRectF(205, 79, 330, 48), Qt.AlignLeft | Qt.AlignVCenter,
                         "ShapeFinder")
        edition_font = QFont("Segoe UI", 17)
        edition_font.setWeight(QFont.DemiBold)
        painter.setFont(edition_font)
        painter.setPen(QColor("#A9D94D"))
        painter.drawText(QRectF(208, 128, 320, 35), Qt.AlignLeft | Qt.AlignVCenter,
                         "LIME EDITION")
        painter.setPen(QColor("#EAF2E5"))
        credit_font = QFont("Segoe UI", 11)
        painter.setFont(credit_font)
        painter.drawText(QRectF(208, 170, 320, 28), Qt.AlignLeft | Qt.AlignVCenter,
                         "by Булавинцев Алексей")

        # Animated lime accent line.
        line_progress = max(0.0, min(1.0, (elapsed - 350) / 900.0))
        painter.setOpacity(fade)
        painter.setPen(QPen(QColor("#B9E85A"), 4, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(70, 244, int(70 + 430 * line_progress), 244)
        painter.setOpacity(1.0)
        painter.setPen(QColor("#73836A"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(QRectF(70, 260, 430, 20), Qt.AlignCenter,
                         "SMART SILHOUETTE SEARCH")
        painter.end()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    splash = SplashScreen()

    def launch_main():
        splash.close()
        window.show()
        window.raise_()
        window.activateWindow()

    splash.show()
    QTimer.singleShot(3000, launch_main)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
