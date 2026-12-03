"""
BORIS
Behavioral Observation Research Interactive Software
Copyright 2012-2026 Olivier Friard

This file is part of BORIS.

  BORIS is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 3 of the License, or
  any later version.

  BORIS is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not see <http://www.gnu.org/licenses/>.

"""

import os
import shutil
import sys


def _stable_qt_plugins():
    # Qt silently skips plugin folders that carry the macOS "hidden" flag, and
    # something on this machine keeps re-applying that flag to the PySide6
    # plugins inside site-packages. Keep a clean copy and point Qt at it.
    if sys.platform != "darwin":
        return
    try:
        import PySide6

        src = os.path.join(os.path.dirname(PySide6.__file__), "Qt", "plugins")
        dst = os.path.join(os.path.expanduser("~"), ".boris_qt", "plugins")
        if not os.path.isdir(src):
            return
        src_stamp = os.stat(src).st_mtime
        if not os.path.isdir(dst) or os.stat(dst).st_mtime != src_stamp:
            shutil.copytree(src, dst, dirs_exist_ok=True)
            os.utime(dst, (src_stamp, src_stamp))
        os.environ["QT_PLUGIN_PATH"] = dst
    except Exception:
        pass


_stable_qt_plugins()

import boris.__main__
