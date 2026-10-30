"""Project-first setup for the AI-assisted animal review workflow."""
import copy
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout
from . import config as cfg
from .animal_review_project import write_project


class ProjectSetup(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle('Start with a BORIS project')
        self.setMinimumWidth(580)
        layout = QVBoxLayout(self)
        text = QLabel('Create or open a project before segmenting animals. Your subject assignments and behavior labels will be saved in this project.')
        text.setWordWrap(True)
        layout.addWidget(text)
        form = QFormLayout()
        self.name = QLineEdit('Animal study')
        self.path = QLineEdit(str(Path(__file__).resolve().parents[2]/'ai_projects'/'Animal study.boris'))
        self.subjects = QLineEdit()
        self.subjects.setPlaceholderText('Optional: Elephant_A, Elephant_B')
        self.behaviors = QLineEdit()
        self.behaviors.setPlaceholderText('Optional state behaviors: walking, resting')
        form.addRow('Project name', self.name)
        form.addRow('Project file', self.path)
        form.addRow('Subjects', self.subjects)
        form.addRow('Behaviors', self.behaviors)
        layout.addLayout(form)
        row = QHBoxLayout()
        browse = QPushButton('Choose save location…')
        browse.clicked.connect(self.browse)
        open_btn = QPushButton('Open existing project…')
        open_btn.clicked.connect(self.open_existing)
        row.addWidget(browse)
        row.addWidget(open_btn)
        layout.addLayout(row)
        self.error = QLabel('')
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        create = buttons.addButton('Create project', QDialogButtonBox.ButtonRole.AcceptRole)
        create.clicked.connect(self.create)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Choose project file', self.path.text(), 'BORIS projects (*.boris)')
        if path:
            self.path.setText(path)

    def create(self):
        try:
            from .ai_assistant import execute_tool
            name = self.name.text().strip()
            if not name:
                raise ValueError('Enter a project name.')
            path = Path(self.path.text().strip()).expanduser()
            if not path.is_absolute():
                raise ValueError('Choose an absolute path for the project file.')
            if path.suffix != '.boris':
                path = path.with_suffix('.boris')
            if path.exists():
                raise ValueError('This file already exists. Open it or choose another file name.')
            pj = copy.deepcopy(cfg.EMPTY_PROJECT)
            execute_tool('create_project', {'project_name':name,
                'subjects':[{'name':s.strip()} for s in self.subjects.text().split(',') if s.strip()],
                'behaviors':[{'code':s.strip(),'type':cfg.STATE_EVENT,'description':s.strip()} for s in self.behaviors.text().split(',') if s.strip()]}, pj)
            pj[cfg.PROJECT_DATE] = datetime.now().isoformat(timespec='seconds')
            write_project(path, pj, exclusive=True)
            self.window.load_project(str(path), False, pj)
            self.accept()
        except Exception as exc:
            self.error.setText(str(exc))

    def open_existing(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open BORIS project', '', 'BORIS projects (*.boris *.boris.gz)')
        if not path:
            return
        try:
            from .project_functions import open_project_json
            filename, changed, pj, msg = open_project_json(path)
            if 'error' in pj:
                raise ValueError(pj['error'])
            self.window.load_project(filename, changed, pj)
            if changed:
                write_project(filename, self.window.pj)
                self.window.projectChanged = False
            self.accept()
        except Exception as exc:
            self.error.setText(str(exc))
