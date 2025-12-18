import os
import sys
import json
import warnings
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QFrame, QFileDialog, QMessageBox,
    QListWidget, QLineEdit, QToolBar, QStatusBar,
    QSplitter, QDialog, QDialogButtonBox, QGroupBox
)
from PySide6.QtCore import Qt, QObject, QSettings, Signal, Slot
from PySide6.QtGui import QPainter, QBrush, QColor, QPixmap, QDragEnterEvent, QDropEvent, QAction
from PySide6.QtCharts import QChart, QChartView, QBarSet, QBarSeries, QBarCategoryAxis, QValueAxis

from tensorflow.keras.models import load_model
from tensorflow.keras import applications
from tensorflow.keras.preprocessing.image import load_img, img_to_array


@dataclass
class AppConfig:
    model_path: str = ""
    class_names: List[str] = field(default_factory=lambda: ["Яблоко", "Авокадо", "Банан", "Ежевика", "Черника", "Вишня"])
    english_class_names: Optional[List[str]] = None
    image_size: tuple = (224, 224)


class ModelHandler(QObject):
    prediction_ready = Signal(dict)
    error_occurred = Signal(str)
    model_loaded = Signal(bool)
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.config = AppConfig()
    
    def load_model_from_file(self, model_path: str) -> bool:
        try:
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Файл модели не найден: {model_path}")
            
            self.model = load_model(model_path, compile=True, safe_mode=False)
            self.config.model_path = model_path
            
            self._load_class_labels(model_path)
            
            self.model_loaded.emit(True)
            return True
            
        except Exception as e:
            error_msg = f"Ошибка загрузки модели: {str(e)}"
            self.error_occurred.emit(error_msg)
            self.model_loaded.emit(False)
            return False
    
    def _load_class_labels(self, model_path: str):
        try:
            model_dir = Path(model_path).parent
            json_paths = [
                model_dir / 'class_labels.json',
                Path.cwd() / 'class_labels.json',
                Path.cwd() / 'training_history.json'
            ]
            
            for json_path in json_paths:
                if json_path.exists():
                    with open(json_path, 'r', encoding='utf-8') as f:
                        labels_data = json.load(f)
                        
                        if 'classes' in labels_data:
                            self.config.english_class_names = labels_data['classes']
                        
                        if 'russian_classes' in labels_data:
                            self.config.class_names = labels_data['russian_classes']
                    
                    if self.config.english_class_names and self.config.class_names:
                        break
            
            if not self.config.english_class_names:
                self.config.english_class_names = ['Apple', 'Avocado', 'Banana', 'Blackberrie', 'Blueberry', 'Cherry']
                
        except Exception as e:
            self.config.english_class_names = ['Apple', 'Avocado', 'Banana', 'Blackberrie', 'Blueberry', 'Cherry']
    
    def set_class_names(self, class_names: List[str]) -> None:
        self.config.class_names = class_names
    
    @Slot(str)
    def predict_image(self, image_path: str) -> None:
        try:
            if not self.model:
                self.error_occurred.emit("Модель не загружена")
                return
            
            if not self.config.class_names or not self.config.english_class_names:
                self.error_occurred.emit("Классы не настроены")
                return
            
            img = load_img(image_path, target_size=self.config.image_size)
            img_array = img_to_array(img)
            
            img_array = applications.efficientnet.preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)
            
            predictions = self.model.predict(img_array, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            result = {
                'class': self.config.class_names[predicted_class_idx],
                'confidence': confidence,
                'all_predictions': {
                    self.config.class_names[i]: float(conf) 
                    for i, conf in enumerate(predictions[0])
                },
                'english_class': self.config.english_class_names[predicted_class_idx],
                'class_index': int(predicted_class_idx),
                'image_path': image_path,
                'raw_predictions': predictions[0].tolist()
            }
            
            self.prediction_ready.emit(result)
            
        except Exception as e:
            self.error_occurred.emit(f"Ошибка предсказания: {str(e)}")


class PlotCanvas(QChartView):
    
    def __init__(self, parent=None):
        self.chart = QChart()
        self.chart.setTheme(QChart.ChartThemeDark)
        self.chart.setBackgroundBrush(QBrush(QColor(30, 30, 30)))
        self.chart.setTitleBrush(QBrush(QColor(255, 255, 255)))
        self.chart.setTitle("Вероятности классов")
        
        super().__init__(self.chart, parent)
        self.setRenderHint(QPainter.Antialiasing)
        
        self.axis_x = QBarCategoryAxis()
        self.axis_y = QValueAxis()
        self.axis_y.setRange(0, 1.0)
        self.axis_y.setTitleText("Вероятность")
        self.axis_y.setTitleBrush(QBrush(Qt.white))
        self.axis_y.setLabelsBrush(QBrush(Qt.white))
        
        self.chart.addAxis(self.axis_y, Qt.AlignLeft)
    
    def plot_predictions(self, predictions: Dict[str, float], title: str = ""):
        self.chart.removeAllSeries()
        self.axis_x.clear()
        
        sorted_items = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        classes = [item[0] for item in sorted_items]
        probabilities = [item[1] for item in sorted_items]
        
        bar_set = QBarSet("Вероятность")
        bar_set.setColor(QColor(100, 150, 200))
        
        for prob in probabilities:
            bar_set.append(prob)
        
        series = QBarSeries()
        series.setLabelsVisible(True)
        series.setLabelsFormat("@valueP")
        series.append(bar_set)
        
        self.chart.addSeries(series)
        
        self.axis_x.append(classes)
        self.axis_x.setLabelsAngle(-45)
        self.axis_x.setLabelsBrush(QBrush(Qt.white))
        
        self.chart.addAxis(self.axis_x, Qt.AlignBottom)
        series.attachAxis(self.axis_x)
        series.attachAxis(self.axis_y)
        
        if title:
            self.chart.setTitle(title)


class DragDropWidget(QFrame):
    
    file_dropped = Signal(str)
    
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameStyle(QFrame.Box)
        self.setLineWidth(2)
        
        layout = QVBoxLayout()
        self.setLayout(layout)
        
        icon_label = QLabel("📁")
        icon_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(icon_label)
        
        self.label = QLabel("Перетащите изображение сюда\nили нажмите для выбора")
        self.label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label)
        
        formats_label = QLabel("Поддерживаемые форматы: JPG, PNG, BMP")
        formats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(formats_label)
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if self._is_image_file(file_path):
                self.file_dropped.emit(file_path)
            else:
                QMessageBox.warning(self, "Ошибка", "Пожалуйста, выберите файл изображения")
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._select_file()
    
    def _select_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите изображение", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tiff);;Все файлы (*)"
        )
        if file_path:
            self.file_dropped.emit(file_path)
    
    def _is_image_file(self, file_path: str) -> bool:
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
        return Path(file_path).suffix.lower() in valid_extensions


class ClassEditorDialog(QDialog):
    
    def __init__(self, class_names: List[str], parent=None):
        super().__init__(parent)
        self.class_names = class_names.copy()
        self.setWindowTitle("Редактор классов фруктов")
        self.setModal(True)
        self.setMinimumSize(500, 400)
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        layout.addWidget(QLabel("Список классов фруктов:"))
        self.list_widget = QListWidget()
        self.list_widget.addItems(self.class_names)
        layout.addWidget(self.list_widget)
        
        control_layout = QHBoxLayout()
        
        self.add_btn = QPushButton("➕ Добавить")
        self.remove_btn = QPushButton("🗑️ Удалить")
        self.up_btn = QPushButton("⬆️ Вверх")
        self.down_btn = QPushButton("⬇️ Вниз")
        self.edit_btn = QPushButton("✏️ Редактировать")
        
        control_layout.addWidget(self.add_btn)
        control_layout.addWidget(self.remove_btn)
        control_layout.addWidget(self.up_btn)
        control_layout.addWidget(self.down_btn)
        control_layout.addWidget(self.edit_btn)
        
        layout.addLayout(control_layout)
        
        input_layout = QHBoxLayout()
        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText("Введите название фрукта...")
        self.save_edit_btn = QPushButton("💾 Сохранить")
        self.cancel_edit_btn = QPushButton("❌ Отмена")
        
        input_layout.addWidget(self.class_input)
        input_layout.addWidget(self.save_edit_btn)
        input_layout.addWidget(self.cancel_edit_btn)
        layout.addLayout(input_layout)
        
        self.save_edit_btn.hide()
        self.cancel_edit_btn.hide()
        
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        layout.addWidget(button_box)
        
        self.add_btn.clicked.connect(self._add_class)
        self.remove_btn.clicked.connect(self._remove_class)
        self.up_btn.clicked.connect(self._move_up)
        self.down_btn.clicked.connect(self._move_down)
        self.edit_btn.clicked.connect(self._edit_class)
        self.save_edit_btn.clicked.connect(self._save_edit)
        self.cancel_edit_btn.clicked.connect(self._cancel_edit)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        
        self._update_buttons_state()
        self.list_widget.currentRowChanged.connect(self._update_buttons_state)
    
    def _update_buttons_state(self):
        has_selection = self.list_widget.currentRow() >= 0
        self.remove_btn.setEnabled(has_selection)
        self.up_btn.setEnabled(has_selection and self.list_widget.currentRow() > 0)
        self.down_btn.setEnabled(has_selection and 
                                self.list_widget.currentRow() < self.list_widget.count() - 1)
        self.edit_btn.setEnabled(has_selection)
    
    def _add_class(self):
        text = self.class_input.text().strip()
        if text and text not in self.class_names:
            self.class_names.append(text)
            self.list_widget.addItem(text)
            self.class_input.clear()
            self._update_buttons_state()
    
    def _remove_class(self):
        row = self.list_widget.currentRow()
        if row >= 0:
            self.class_names.pop(row)
            self.list_widget.takeItem(row)
            self._update_buttons_state()
    
    def _move_up(self):
        row = self.list_widget.currentRow()
        if row > 0:
            item = self.list_widget.takeItem(row)
            self.list_widget.insertItem(row - 1, item)
            self.list_widget.setCurrentRow(row - 1)
            self.class_names.insert(row - 1, self.class_names.pop(row))
            self._update_buttons_state()
    
    def _move_down(self):
        row = self.list_widget.currentRow()
        if row < self.list_widget.count() - 1:
            item = self.list_widget.takeItem(row)
            self.list_widget.insertItem(row + 1, item)
            self.list_widget.setCurrentRow(row + 1)
            self.class_names.insert(row + 1, self.class_names.pop(row))
            self._update_buttons_state()
    
    def _edit_class(self):
        row = self.list_widget.currentRow()
        if row >= 0:
            current_text = self.class_names[row]
            self.class_input.setText(current_text)
            self.class_input.selectAll()
            self.class_input.setFocus()
            self.save_edit_btn.show()
            self.cancel_edit_btn.show()
            self.editing_row = row
    
    def _save_edit(self):
        text = self.class_input.text().strip()
        if text and hasattr(self, 'editing_row'):
            self.class_names[self.editing_row] = text
            self.list_widget.item(self.editing_row).setText(text)
            self._cancel_edit()
    
    def _cancel_edit(self):
        self.class_input.clear()
        self.save_edit_btn.hide()
        self.cancel_edit_btn.hide()
        self._update_buttons_state()
    
    def get_class_names(self) -> List[str]:
        return self.class_names


class ClassificationTab(QWidget):
    
    def __init__(self, model_handler: ModelHandler):
        super().__init__()
        self.model_handler = model_handler
        self.current_image_path = None
        self._init_ui()
        self._connect_signals()
    
    def _init_ui(self):
        layout = QVBoxLayout()
        
        main_splitter = QSplitter(Qt.Horizontal)
        
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        self.drag_drop_widget = DragDropWidget()
        self.drag_drop_widget.setMinimumHeight(200)
        left_layout.addWidget(self.drag_drop_widget)
        
        button_layout = QHBoxLayout()
        self.clear_btn = QPushButton("🗑️ Очистить")
        self.classify_btn = QPushButton("🔍 Классифицировать")
        self.classify_btn.setEnabled(False)
        
        button_layout.addWidget(self.clear_btn)
        button_layout.addWidget(self.classify_btn)
        left_layout.addLayout(button_layout)
        
        preview_group = QGroupBox("Предпросмотр изображения")
        preview_layout = QVBoxLayout()
        
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(300, 300)
        self.preview_label.setText("Изображение не загружено")
        preview_layout.addWidget(self.preview_label)
        
        preview_group.setLayout(preview_layout)
        left_layout.addWidget(preview_group)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        results_group = QGroupBox("Результаты классификации")
        results_layout = QVBoxLayout()
        
        self.plot_canvas = PlotCanvas()
        self.plot_canvas.setMinimumHeight(300)
        results_layout.addWidget(self.plot_canvas)
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setPlaceholderText("Результаты появятся здесь после классификации...")
        results_layout.addWidget(self.results_text)
        
        results_group.setLayout(results_layout)
        right_layout.addWidget(results_group)
        
        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([400, 600])
        
        layout.addWidget(main_splitter)
        self.setLayout(layout)
    
    def _connect_signals(self):
        self.drag_drop_widget.file_dropped.connect(self._load_image)
        self.clear_btn.clicked.connect(self._clear_all)
        self.classify_btn.clicked.connect(self._classify_image)
        self.model_handler.model_loaded.connect(self._update_buttons_state)
        self.model_handler.prediction_ready.connect(self._display_results)
        self.model_handler.error_occurred.connect(self._handle_error)
    
    @Slot(str)
    def _load_image(self, file_path: str):
        try:
            pixmap = QPixmap(file_path)
            if pixmap.isNull():
                QMessageBox.warning(self, "Ошибка", "Не удалось загрузить изображение")
                return
            
            scaled_pixmap = pixmap.scaled(
                400, 400, 
                Qt.AspectRatioMode.KeepAspectRatio, 
                Qt.TransformationMode.SmoothTransformation
            )
            
            self.preview_label.setPixmap(scaled_pixmap)
            self.preview_label.setText("")
            self.current_image_path = file_path
            
            self._update_buttons_state()
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка загрузки изображения: {str(e)}")
    
    @Slot()
    def _clear_all(self):
        self.preview_label.clear()
        self.preview_label.setText("Изображение не загружено")
        self.results_text.clear()
        self.current_image_path = None
        self._update_buttons_state()
    
    @Slot()
    def _classify_image(self):
        if self.current_image_path and self.model_handler.model:
            self.classify_btn.setEnabled(False)
            self.classify_btn.setText("⏳ Обработка...")
            self.model_handler.predict_image(self.current_image_path)
    
    @Slot(dict)
    def _display_results(self, results: dict):
        self.classify_btn.setEnabled(True)
        self.classify_btn.setText("🔍 Классифицировать")
        
        self.plot_canvas.plot_predictions(
            results['all_predictions'],
            f"Классификация: {results['class']} ({results['confidence']:.1%})"
        )
        
        output = self._format_results_text(results)
        self.results_text.setMarkdown(output)
    
    def _format_results_text(self, results: dict) -> str:
        sorted_predictions = sorted(
            results['all_predictions'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        text = f"""#

**Распознанный фрукт:** **{results['class']}**  
**Уверенность:** {results['confidence']:.1%}

##

"""
        
        for class_name, confidence in sorted_predictions:
            bar_length = 20
            filled = int(confidence * bar_length)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            if confidence > 0.8:
                confidence_text = f"**{confidence:.1%}** 🟢"
            elif confidence > 0.5:
                confidence_text = f"**{confidence:.1%}** 🟡"
            else:
                confidence_text = f"{confidence:.1%} 🔴"
            
            text += f"- **{class_name}:** {confidence_text}  \n  `{bar}`\n"
        
        text += f"""
---

**Детали:**
- **Английское название:** {results.get('english_class', 'N/A')}
- **Индекс класса:** {results.get('class_index', 'N/A')}
- **Файл:** `{Path(results['image_path']).name}`
"""
        
        return text
    
    @Slot(str)
    def _handle_error(self, error_message: str):
        self.classify_btn.setEnabled(True)
        self.classify_btn.setText("🔍 Классифицировать")
        QMessageBox.critical(self, "Ошибка", error_message)
    
    @Slot(bool)
    def _update_buttons_state(self, model_loaded: bool = None):
        has_image = self.current_image_path is not None
        has_model = self.model_handler.model is not None
        
        self.clear_btn.setEnabled(has_image)
        self.classify_btn.setEnabled(has_image and has_model)


class MainWindow(QMainWindow):
    
    def __init__(self):
        super().__init__()
        self.settings = QSettings("FruitClassifier", "AppSettings")
        self.model_handler = ModelHandler()
        self._init_ui()
        self._connect_signals()
        self._load_settings()
    
    def _init_ui(self):
        self.setWindowTitle("🍎 Классификатор фруктов")
        self.setMinimumSize(1200, 700)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        self.classification_tab = ClassificationTab(self.model_handler)
        layout.addWidget(self.classification_tab)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готов к работе")
        
        self._create_toolbar()
    
    def _create_toolbar(self):
        toolbar = QToolBar("Основные действия")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        
        load_model_action = QAction("📂 Загрузить модель", self)
        load_model_action.triggered.connect(self._load_model)
        
        auto_load_action = QAction("⚡ Автозагрузка", self)
        auto_load_action.triggered.connect(self._auto_load_model)
        
        edit_classes_action = QAction("✏️ Редактировать классы", self)
        edit_classes_action.triggered.connect(self._edit_classes)
        
        about_action = QAction("ℹ️ О программе", self)
        about_action.triggered.connect(self._show_about)
        
        exit_action = QAction("🚪 Выход", self)
        exit_action.triggered.connect(self.close)
        
        toolbar.addAction(load_model_action)
        toolbar.addAction(auto_load_action)
        toolbar.addAction(edit_classes_action)
        toolbar.addSeparator()
        toolbar.addAction(about_action)
        toolbar.addSeparator()
        toolbar.addAction(exit_action)
    
    def _connect_signals(self):
        self.model_handler.model_loaded.connect(self._on_model_loaded)
        self.model_handler.error_occurred.connect(self._on_error)
    
    def _load_settings(self):
        try:
            class_names = self.settings.value("class_names")
            if class_names:
                self.model_handler.set_class_names(class_names)
            
            model_path = self.settings.value("model_path")
            if model_path and Path(model_path).exists():
                self.model_handler.load_model_from_file(model_path)
            else:
                self._auto_load_model(show_message=False)
                
        except Exception as e:
            print(f"Ошибка загрузки настроек: {e}")
    
    def _save_settings(self):
        try:
            self.settings.setValue("class_names", self.model_handler.config.class_names)
            self.settings.setValue("model_path", self.model_handler.config.model_path)
        except Exception as e:
            print(f"Ошибка сохранения настроек: {e}")
    
    def _load_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл модели",
            "",
            "Модели Keras (*.h5 *.keras);;Все файлы (*)"
        )
        
        if file_path:
            self.status_bar.showMessage("Загрузка модели...")
            success = self.model_handler.load_model_from_file(file_path)
            if success:
                self._save_settings()
    
    def _auto_load_model(self, show_message: bool = True):
        model_paths = [
            'fruit_classifier_model.h5',
            'fruit_classifier_model.keras',
            'best_model.h5',
            'best_model_phase2.h5',
            Path.cwd() / 'fruit_classifier_model.h5',
            Path.cwd() / 'fruit_classifier_model.keras',
        ]
        
        for model_path in model_paths:
            model_path_str = str(model_path) if isinstance(model_path, Path) else model_path
            if Path(model_path_str).exists():
                self.status_bar.showMessage(f"Загрузка модели: {model_path_str}")
                success = self.model_handler.load_model_from_file(model_path_str)
                if success:
                    if show_message:
                        QMessageBox.information(
                            self, "Успех", 
                            f"Модель успешно загружена: {Path(model_path_str).name}\n"
                            f"Количество классов: {len(self.model_handler.config.class_names)}"
                        )
                    self._save_settings()
                    return
        
        if show_message:
            QMessageBox.warning(
                self, "Внимание", 
                "Модель не найдена. Пожалуйста:\n"
                "1. Обучите модель через train_model.py\n"
                "2. Или выберите файл модели вручную"
            )
    
    def _edit_classes(self):
        current_classes = self.model_handler.config.class_names
        dialog = ClassEditorDialog(current_classes, self)
        
        if dialog.exec() == QDialog.Accepted:
            new_classes = dialog.get_class_names()
            self.model_handler.set_class_names(new_classes)
            self._save_settings()
            self.status_bar.showMessage(
                f"Классы обновлены: {len(new_classes)} фруктов"
            )
    
    def _show_about(self):
        QMessageBox.about(
            self,
            "О программе",
            "🍎 <b>Классификатор фруктов</b><br><br>"
            "Программа для классификации изображений фруктов с использованием нейронных сетей.<br><br>"
            "<b>Поддерживаемые классы:</b><br>"
            "• Яблоко<br>"
            "• Авокадо<br>"
            "• Банан<br>"
            "• Ежевика<br>"
            "• Черника<br>"
            "• Вишня<br><br>"
            "<b>Формат модели:</b> Keras (.h5, .keras)<br>"
            "<b>Архитектура:</b> EfficientNetB0<br>"
            "<b>Размер изображения:</b> 224×224 пикселей"
        )
    
    @Slot(bool)
    def _on_model_loaded(self, success: bool):
        if success:
            model_name = Path(self.model_handler.config.model_path).name
            class_count = len(self.model_handler.config.class_names)
            self.status_bar.showMessage(
                f"✓ Модель загружена: {model_name} | Классов: {class_count}"
            )
        else:
            self.status_bar.showMessage("✗ Ошибка загрузки модели")
    
    @Slot(str)
    def _on_error(self, error_message: str):
        QMessageBox.critical(self, "Ошибка", error_message)
        self.status_bar.showMessage("✗ Произошла ошибка")
    
    def closeEvent(self, event):
        self._save_settings()
        event.accept()


def main():
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()