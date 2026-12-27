"""合規：舊的那一側還可以拿舊替身，也可以單向拿共用件。"""
from aosr.physics.old_rom import OldRom
from aosr.physics.shared_matrix import MATRIX

KEEP = (OldRom, MATRIX)
