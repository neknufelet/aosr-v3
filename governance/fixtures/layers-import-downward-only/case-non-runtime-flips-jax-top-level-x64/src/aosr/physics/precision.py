"""違規：第三層用最上層的上下文入口把這一段切成六十四位元。"""
import jax


def solve() -> None:
    with jax.enable_x64(True):
        pass
