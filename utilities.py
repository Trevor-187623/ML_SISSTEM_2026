import re
from pathlib import Path

import pyarrow.parquet as pq
import turicreate as tc


# pbin filenames for each stream we care about
PBIN_FILES = {
    "affdex":        "Affectiva_AFFDEX_ET_Affectiva_AffectivaCameraDevice.csv.pbin",
    "eyetracker":    "ET_Eyetracker.csv.pbin",
    "slide_events":  "Native_SlideEvents.csv.pbin",
    "user_input":    "Native_UserInputEvents.csv.pbin",
    "sys_monitor":   "System_Load_Monitor_iMotions.SysMonitor@1_ET_EventAPI_ExternDevice.csv.pbin",
}

# subject folder name must start with a number, e.g. "6.f3388c3d-..."
SUBJECT_DIR_PATTERN = re.compile(r"^(\d+)\..+")


# return subject folders sorted by their number prefix
def list_subjects(data_dir):
    data_dir = Path(data_dir)
    matches = []
    for p in data_dir.iterdir():
        if not p.is_dir():
            continue
        m = SUBJECT_DIR_PATTERN.match(p.name)
        if m:
            matches.append((int(m.group(1)), p))
    return [p for _, p in sorted(matches)]


def subject_id(subject_dir):
    return Path(subject_dir).name


# read one parquet sidecar into an SFrame, keeping column order
def load_pbin(path):
    table = pq.read_table(str(path))
    sf = tc.SFrame(table.to_pydict())
    return sf[table.schema.names]


# load every stream we know about for one subject
def load_subject(subject_dir):
    subject_dir = Path(subject_dir)
    out = {}
    for key, fname in PBIN_FILES.items():
        path = subject_dir / fname
        if path.exists():
            out[key] = load_pbin(path)
    return out


# turn the slide_events stream into (task, start_ms, end_ms) rows
def task_windows(slide_events):
    media = slide_events[slide_events['SlideEvent'].is_in(['StartMedia', 'EndMedia'])]
    starts = (media[media['SlideEvent'] == 'StartMedia']
              [['SourceStimuliName', 'Timestamp']]
              .rename({'SourceStimuliName': 'task', 'Timestamp': 'start_ms'}))
    ends = (media[media['SlideEvent'] == 'EndMedia']
            [['SourceStimuliName', 'Timestamp']]
            .rename({'SourceStimuliName': 'task', 'Timestamp': 'end_ms'}))
    return starts.join(ends, on='task').sort('start_ms')


# mean of col in [start_ms, end_ms], skip NaNs
def mean_in_range(sf, col, start_ms, end_ms):
    w = sf[(sf['Timestamp'] >= start_ms) & (sf['Timestamp'] <= end_ms)]
    return w[col].dropna().mean()


# one row of metadata + 5 biometric means for a single task window
# task_meta maps task name -> (task_type, condition, learning_state)
def build_feature_row(streams, task, start_ms, end_ms, subject_id, task_meta):
    task_type, condition, learning_state = task_meta[task]
    et = streams['eyetracker']
    af = streams['affdex']
    return {
        'subject_id':       subject_id,
        'task':             task,
        'task_type':        task_type,
        'condition':        condition,
        'learning_state':   learning_state,
        'pupil_mean':       mean_in_range(et, 'ET_PupilLeft', start_ms, end_ms),
        'valence_mean':     mean_in_range(af, 'Valence',      start_ms, end_ms),
        'confusion_mean':   mean_in_range(af, 'Confusion',    start_ms, end_ms),
        'brow_furrow_mean': mean_in_range(af, 'Brow Furrow',  start_ms, end_ms),
        'blink_rate_mean':  mean_in_range(af, 'BlinkRate',    start_ms, end_ms),
    }
