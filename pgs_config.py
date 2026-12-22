"""Runtime paths for the queue and its OCR subprocesses."""

import os
from pathlib import Path
import shutil

CODE_DIR = Path(__file__).resolve().parent
TMP_ROOT = Path(os.environ.get('TMPDIR', str(Path.home() / '.cache' / 'extract-pgs'))).expanduser().resolve()
WORK = Path(os.environ.get('PGS_WORK_DIR', str(TMP_ROOT / 'queue'))).expanduser().resolve()
WORK_SUBDIR = os.environ.get('PGS_MOVIE_WORK_SUBDIR', '.pgs-tmp')
if '/' in WORK_SUBDIR or '\\' in WORK_SUBDIR or WORK_SUBDIR in {'', '.', '..'}:
    raise ValueError(f'PGS_MOVIE_WORK_SUBDIR must be a single directory name: {WORK_SUBDIR!r}')
MANIFEST = Path(os.environ.get('PGS_MANIFEST', str(WORK / 'queue.md'))).expanduser().resolve()
MODEL_ROOT = Path(os.environ.get('PGS_MODEL_ROOT', str(Path.home() / '.local' / 'share' / 'extract-pgs' / 'models'))).expanduser().resolve()
SECONV = shutil.which(os.environ.get('PGS_SECONV', 'seconv'))
TESSDATA_ENG = Path(os.environ.get('PGS_TESSDATA_ENG', '/usr/share/tesseract-ocr/5/tessdata/eng.traineddata')).expanduser().resolve()


def is_allowed_work_path(path, media_root=None):
    """Allow TMPDIR or a per-movie hidden work subdirectory; never /tmp or movie root."""
    resolved = Path(path).resolve()
    if resolved == Path('/tmp') or resolved.is_relative_to('/tmp'):
        return False
    tmp_root = Path(os.environ.get('TMPDIR', str(TMP_ROOT))).expanduser().resolve()
    if tmp_root != Path('/tmp') and not tmp_root.is_relative_to('/tmp') and resolved.is_relative_to(tmp_root):
        return True
    root_value = media_root if media_root is not None else os.environ.get('PGS_MEDIA_ROOT')
    if root_value:
        root = Path(root_value).expanduser().resolve()
        if resolved.is_relative_to(root):
            parts = resolved.relative_to(root).parts
            if len(parts) >= 3 and parts[2] == WORK_SUBDIR:
                return True
    return False
