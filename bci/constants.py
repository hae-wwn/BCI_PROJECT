"""Unicorn Hybrid Black constants."""

FS = 250  # Hz, fixed on the Unicorn
CH_NAMES = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]  # EEG 1..8
N_EEG = 8

# Trial labels stored in recordings (format v3)
REST, LEFT, RIGHT = 0, 1, 2
LABEL_NAMES = {REST: "기준선(가만히)", LEFT: "왼손", RIGHT: "오른손"}
LABEL_SCHEME = "0=rest(baseline),1=left,2=right"
# Binary classes used inside the left/right decoder: 0 = left, 1 = right
CLASS_NAMES = {0: "왼손", 1: "오른손"}
