"""合規：直解的公開入口，只拿更底層的與登記過的舊檔。"""
from aosr.physics import shared_matrix, solver

KEEP = (shared_matrix, solver)
