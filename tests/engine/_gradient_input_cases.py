"""梯度搜尋考卷共用的輸入檔：三份小房間方案、縮短步數的設定檔、現在的物理身分，與把一面牆換成固定阻抗（不碰舊替身）。
"""
from __future__ import annotations


from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room
from aosr.reporting import physics_identity as identity_module

# 命令列小房：只放大房殼，喇叭與座位不變；尺寸取到反射窗 20 ms 下每一對喇叭與測點都證明得了完整覆蓋
# （#1468 量過：2.4×1.8×1.5 與 2.5×2×1.5 到第 8 階都不行，高度拉到 2.2 m 還有一對不行）。
CLI_ROOM = Room(2.4, 1.8, 2.4)


def _current_identity() -> str:
    return identity_module.physics_identity(capabilities=load_capabilities(config_path("capabilities.toml")),
                                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
