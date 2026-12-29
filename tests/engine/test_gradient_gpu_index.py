"""#2080 第三階段搜尋指定顯卡（命令列那一側）：``start``／``resume`` 的 ``--gpu-index N``。

指定了：父行程自己（開跑前的固定材料核對與試解在父行程裡用顯卡）和搜尋工人行程都只看得見第 N 張卡
（``CUDA_DEVICE_ORDER=PCI_BUS_ID``＋``CUDA_VISIBLE_DEVICES=N``，編號跟 ``nvidia-smi -L`` 一樣）；
自動分批讀的是行程看得見的第一張卡，所以讀到的就是指定的那張。沒指定：一格都不寫，跟以前一樣。
卡的編號不進搜尋身分（資料夾名、``project.json``）：同一個輸入換一張卡跑，資料夾與帳本要相同（#2080 驗收第 5 條）。

這一支不碰真的顯卡：子行程換成假的（只記環境），裝置資訊換成假的兩張卡。
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import jax
import pytest

from aosr.gradient import cli, frequency_batch
from aosr.gradient.frequency_batch import automatic_frequency_batch, frequency_batch_for
from aosr.physics.fem_reduced import ReducedModel

VISIBLE, ORDER = "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"
# 兩張假卡：0 號是 RTX 3060 的 JAX 預設記憶體池上限（11-29 實測），1 號故意小一截，看自動分批讀的是哪一張。
CARD_LIMITS = (9_367_830_528, 4_000_000_000)


class _Card:
    platform = "gpu"

    def __init__(self, limit: int) -> None:
        self.limit = limit

    def memory_stats(self) -> dict[str, int]:
        return {"bytes_limit": self.limit}


def _visible_cards(env: dict[str, str]) -> list[_Card]:
    """假的 CUDA：照子行程環境的 ``CUDA_VISIBLE_DEVICES`` 決定行程看得見哪幾張；沒寫就全部看得見（0 號排第一）。"""
    cards = [_Card(limit) for limit in CARD_LIMITS]
    mask = env.get(VISIBLE)
    return cards if mask is None else [cards[int(item)] for item in mask.split(",")]


class _FakeProcess:
    def wait(self) -> int:
        return 0


def _spawned_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpu_index: int | None | Literal["absent"] = "absent",
                 ) -> dict[str, str]:
    """叫一次顯卡搜尋的 ``_spawn_and_wait``（``absent``＝照舊不給這一格），子行程換成假的，回它拿到的環境。"""
    seen: list[dict[str, str]] = []

    def popen(command: list[str], **options: object) -> _FakeProcess:
        seen.append(dict(cast(dict[str, str], options["env"])))
        return _FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", popen)
    with (tmp_path / "lock").open("w") as handle:
        if gpu_index == "absent":
            assert cli._spawn_and_wait(tmp_path, "start", handle.fileno(), device="gpu") == 0  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        else:
            assert cli._spawn_and_wait(tmp_path, "start", handle.fileno(), device="gpu", gpu_index=gpu_index) == 0  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    (env,) = seen
    return env


@pytest.fixture
def clean_cuda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """先寫再刪：monkeypatch 記下「原本沒有」，考卷裡被寫進 os.environ 的兩格收尾時一定清掉。"""
    for name in (VISIBLE, ORDER):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


def _model(rank: int, patches: int, frequencies: int) -> ReducedModel:
    matrices = SimpleNamespace(stiffness=SimpleNamespace(shape=(rank, rank)), boundary=SimpleNamespace(shape=(patches, 1, 1)))
    return cast(ReducedModel, SimpleNamespace(matrices=matrices, frequencies_hz=[0.0] * frequencies, fixed_layers=()))


def test_worker_sees_only_the_chosen_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_cuda_env: None) -> None:
    """抓工人行程看得見每一張卡（環境只繼承固定幾格，遮罩不帶就掉了）、或編號跟 nvidia-smi 的順序不同。"""
    env = _spawned_env(monkeypatch, tmp_path, 1)
    assert env[VISIBLE] == "1" and env[ORDER] == "PCI_BUS_ID"


def test_no_card_chosen_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_cuda_env: None) -> None:
    """控制組：沒指定卡時子行程環境跟以前逐格相同（不多寫遮罩，也不從父行程帶）。"""
    before = _spawned_env(monkeypatch, tmp_path)
    monkeypatch.setenv(VISIBLE, "0")  # 父行程自己有遮罩也不轉交：以前就不轉交
    assert VISIBLE not in before and ORDER not in before
    assert VISIBLE not in _spawned_env(monkeypatch, tmp_path, None)


def test_automatic_batch_reads_the_chosen_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_cuda_env: None) -> None:
    """抓自動分批讀的是 0 號卡而不是指定的那張：工人行程（照它拿到的環境）看得見的第一張要是 1 號。"""
    model = _model(3674, 25, 188)  # 11-29 那份會爆卡的替身大小

    def batch_for(limit: int) -> int | None:
        return automatic_frequency_batch(rank=3674, patches=25, frequencies=188, complex_bytes=8,
                                         budget_bytes=int(frequency_batch.GPU_MEMORY_SHARE * limit),
                                         max_batch=frequency_batch.GPU_MAX_FREQUENCY_BATCH)
    assert batch_for(CARD_LIMITS[0]) != batch_for(CARD_LIMITS[1])  # 兩張假卡分得出來，這一題才有鑑別力
    for index, limit in ((1, CARD_LIMITS[1]), (0, CARD_LIMITS[0])):
        env = _spawned_env(monkeypatch, tmp_path, index)
        monkeypatch.setattr(jax, "devices", lambda env=env: _visible_cards(env))
        assert frequency_batch.device_memory_budget() == int(frequency_batch.GPU_MEMORY_SHARE * limit)
        assert frequency_batch_for(None, model, single_precision=True) == batch_for(limit)


def _start_argv(*extra: str) -> list[str]:
    return ["start", "--scheme", "s.json", "--surrogate", "rom.npz", "--presets", "a,a,a,a,a,a", "--purpose", "p",
            "--root", "root", *extra]


def _record_command(monkeypatch: pytest.MonkeyPatch, name: str) -> list[dict[str, str | None]]:
    """把子命令換成只記「那一刻 os.environ 的兩格」：父行程在任何顯卡動作之前就要寫好遮罩。"""
    seen: list[dict[str, str | None]] = []

    def command(args: object) -> int:
        seen.append({VISIBLE: os.environ.get(VISIBLE), ORDER: os.environ.get(ORDER)})
        return 0
    monkeypatch.setitem(cli._COMMANDS, name, (cli._COMMANDS[name][0], command))
    return seen


def _cards(monkeypatch: pytest.MonkeyPatch, count: int | None) -> None:
    _nvidia_smi(monkeypatch, "" if count is None else _listed(*range(count)))


def test_start_masks_the_parent_before_anything_runs(monkeypatch: pytest.MonkeyPatch, clean_cuda_env: None,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """抓只遮工人、沒遮父行程：開跑前的固定材料核對與試解在父行程裡上顯卡，沒遮就跑到 0 號卡。"""
    _cards(monkeypatch, 2)
    seen = _record_command(monkeypatch, "start")
    assert cli.main(_start_argv("--device", "gpu", "--gpu-index", "1")) == 0
    assert seen == [{VISIBLE: "1", ORDER: "PCI_BUS_ID"}]
    assert "只用第 1 號顯卡" in capsys.readouterr().err


def test_start_without_card_is_unchanged(monkeypatch: pytest.MonkeyPatch, clean_cuda_env: None) -> None:
    """控制組：沒給 --gpu-index 就不查卡、不寫遮罩。"""
    def no_query() -> int:
        raise AssertionError("沒指定卡就不該去數卡")
    from aosr.gradient import gpu_cards
    monkeypatch.setattr(gpu_cards, "card_numbers", no_query)
    seen = _record_command(monkeypatch, "start")
    assert cli.main(_start_argv("--device", "gpu")) == 0
    assert seen == [{VISIBLE: None, ORDER: None}]


@pytest.mark.parametrize(("extra", "count", "message"), [
    (("--device", "cpu", "--gpu-index", "0"), 2, "只有 --device gpu"),
    (("--gpu-index", "0"), 2, "只有 --device gpu"),  # 裝置預設 cpu
    (("--device", "gpu", "--gpu-index", "2"), 2, "這台只有 2 張顯卡（0 到 1 號）"),
    (("--device", "gpu", "--gpu-index", "0"), None, "數不出這台有幾張顯卡"),
])
def test_start_refuses_a_card_it_cannot_use(monkeypatch: pytest.MonkeyPatch, clean_cuda_env: None,
                                            capsys: pytest.CaptureFixture[str], extra: tuple[str, ...],
                                            count: int | None, message: str) -> None:
    """抓指定了處理器還收卡號、指定了不存在的卡、或數不出卡也照開（開下去工人才說找不到顯卡，白等開跑前核對）。"""
    _cards(monkeypatch, count)
    seen = _record_command(monkeypatch, "start")
    assert cli.main(_start_argv(*extra)) == cli.EXIT_FAILED
    assert seen == [] and message in capsys.readouterr().err
    assert VISIBLE not in os.environ


@pytest.mark.parametrize("text", ["-1", "x", "1.0"])
def test_card_number_must_be_a_plain_number(text: str) -> None:
    with pytest.raises(SystemExit) as refused:
        cli._parser().parse_args(_start_argv("--device", "gpu", "--gpu-index", text))
    assert refused.value.code == 2


def _resume_project(monkeypatch: pytest.MonkeyPatch, device: str) -> list[dict[str, object]]:
    """接續要用的幾格換成假的（物理身分、輸入核對都過），``_spawn_and_wait`` 只記參數。"""
    from aosr.config import capabilities, directivity_defaults
    from aosr.gradient import run
    from aosr.reporting import physics_identity

    project = SimpleNamespace(device=device, capabilities_path="caps", physics_identity="same",
                              template_settings_fingerprint="t", program_fingerprint="p")
    monkeypatch.setattr(run, "read_project", lambda folder: project)
    monkeypatch.setattr(run, "check_inputs", lambda project: None)
    monkeypatch.setattr(capabilities, "load_capabilities", lambda path: None)
    monkeypatch.setattr(directivity_defaults, "load_directivity_defaults", lambda path: None)
    monkeypatch.setattr(physics_identity, "physics_identity", lambda **kwargs: "same")
    calls: list[dict[str, object]] = []

    def spawn(folder: Path, mode: str, lock_fd: int, **kwargs: object) -> int:
        calls.append({"mode": mode, **kwargs, VISIBLE: os.environ.get(VISIBLE)})
        return 0
    monkeypatch.setattr(cli, "_spawn_and_wait", spawn)
    return calls


def test_resume_runs_on_the_chosen_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_cuda_env: None) -> None:
    """抓接續忘了卡號（照舊跑到 0 號卡、跟另一張卡上的搜尋搶同一張）。"""
    _cards(monkeypatch, 2)
    calls = _resume_project(monkeypatch, "gpu")
    assert cli.main(["resume", str(tmp_path), "--gpu-index", "1"]) == 0
    assert calls == [{"mode": "resume", "device": "gpu", "gpu_index": 1, VISIBLE: "1"}]


def test_resume_without_card_is_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_cuda_env: None) -> None:
    """抓沒指定卡時多帶一格 ``gpu_index``：呼叫形狀要跟主線一模一樣，舊考卷換上去的假函式才收得下。"""
    calls = _resume_project(monkeypatch, "gpu")
    assert cli.main(["resume", str(tmp_path)]) == 0
    assert calls == [{"mode": "resume", "device": "gpu", VISIBLE: None}]


def test_resume_refuses_a_card_for_a_processor_search(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                      clean_cuda_env: None, capsys: pytest.CaptureFixture[str]) -> None:
    _cards(monkeypatch, 2)
    calls = _resume_project(monkeypatch, "cpu")
    assert cli.main(["resume", str(tmp_path), "--gpu-index", "0"]) == cli.EXIT_FAILED
    assert calls == [] and "只有顯卡搜尋" in capsys.readouterr().err


def test_card_number_stays_out_of_the_search_identity() -> None:
    """抓卡號進了資料夾名：同一個輸入在 0 號、1 號卡各跑一次要落在同名資料夾、帳本可以逐列比（#2080 驗收第 5 條）。"""
    import inspect

    from aosr.gradient import run

    assert "gpu" not in "".join(inspect.signature(run.gradient_id).parameters)
    assert not any("gpu" in name for name in run.GradientProject.model_fields)


MIG_LINES = ("  MIG 1g.5gb     Device  0: (UUID: MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f)\n"
             "  MIG 1g.10gb+me Device  1: (UUID: MIG-GPU-5d5ba0d6-d33d-2b2c-524d-9e3d8d2b8a77/7/0)\n")


def _nvidia_smi(monkeypatch: pytest.MonkeyPatch, *answers: object) -> None:
    """``nvidia-smi -L`` 依序回這幾個答案（字串＝成功列出的內容；其餘是整份結果或要丟的例外）；只有一個就一直回它。"""
    left = list(answers)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command == ["/usr/bin/nvidia-smi", "-L"]
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, str):
            return subprocess.CompletedProcess([], 0, answer, "")
        return cast(subprocess.CompletedProcess[str], answer)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", run)


def _listed(*cards: int) -> str:
    return "".join(f"GPU {card}: NVIDIA GeForce RTX 3060 (UUID: GPU-{card}{place})\n" for place, card in enumerate(cards))


@pytest.mark.parametrize("printed", [_listed(0, 1).encode() + b"\xff\n", _listed(0).encode() + b"GPU " + b"1" * 4350 + b": NVIDIA (UUID: x)\n"],
                         ids=["解不開的位元組", "編號長到轉不了整數"])
def test_unreadable_output_is_unknown_not_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, printed: bytes) -> None:
    """抓 nvidia-smi 印了壞掉的東西時丟出 Python 自己的錯，搜尋清單跟著整張讀不到：一律當數不出來。"""
    from aosr.gradient import gpu_cards

    (tmp_path / "printed").write_bytes(printed)
    fake = tmp_path / "nvidia-smi"
    fake.write_text(f"#!/bin/sh\ncat '{tmp_path / 'printed'}'\n", encoding="utf-8")
    fake.chmod(0o700)
    monkeypatch.setattr(shutil, "which", lambda name: str(fake))
    assert gpu_cards.card_numbers() is None


def test_card_numbers_read_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    """讀 ``nvidia-smi -L`` 每一行寫的編號；查不到（沒裝、離開碼非零、逾時）回 None，不猜 1；每叫一次就問一次。"""
    from aosr.gradient import gpu_cards

    _nvidia_smi(monkeypatch, _listed(0, 1), subprocess.CompletedProcess([], 9, _listed(0), "x"),
                subprocess.TimeoutExpired("nvidia-smi", 1), _listed(0, 2), _listed(0) + "  MIG 1g.5gb     Device  0: (UUID: MIG-a)\n")
    assert [gpu_cards.card_numbers() for _ in range(5)] == [(0, 1), None, None, (0, 2), (0,)]
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert gpu_cards.card_numbers() is None


@pytest.mark.parametrize(("listed", "card", "message"), [
    (_listed(0, 2), 1, "沒有 1 號"),                       # 中間缺一張：1 號不在（以前照行數算成 0、1）
    (_listed(0, 2), 2, None),                              # 2 號真的在
    (_listed(1), 0, "沒有 0 號"),
    ("GPU ERROR\n", 0, "數不出這台有幾張顯卡"),
    (_listed(0) + "Unable to determine the device handle for GPU0000:02:00.0: Unknown Error\n", 0, "數不出這台有幾張顯卡"),
    (_listed(0, 0), 0, "數不出這台有幾張顯卡"),            # 編號重複
    ("", 0, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "  GPU ERROR\n", 1, "數不出這台有幾張顯卡"),               # 錯誤行縮排了也是認不得
    (_listed(0, 1) + "  GPU 1: duplicate\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "\tUnable to determine the device handle\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + "  MIG ERROR\n", 1, "數不出這台有幾張顯卡"),               # MIG 開頭但不是細項
    (_listed(0) + "GPU 1: \n", 1, "數不出這台有幾張顯卡"),                      # 只有編號、沒有裝置描述
    (_listed(0) + "GPU 1: Unknown Error\n", 1, "數不出這台有幾張顯卡"),
    (_listed(0, 1) + MIG_LINES, 1, None),                                       # 對照：合法的 MIG 細項照收
])
def test_cards_go_by_the_numbers_nvidia_smi_prints(monkeypatch: pytest.MonkeyPatch, clean_cuda_env: None,
                                                   capsys: pytest.CaptureFixture[str], listed: str, card: int, message: str | None) -> None:
    """抓拿「GPU 開頭的有幾行」當編號：缺號時收了不在的卡、拒了真的在的卡，錯誤訊息也被數成一張卡。"""
    _nvidia_smi(monkeypatch, listed)
    seen = _record_command(monkeypatch, "start")
    code = cli.main(_start_argv("--device", "gpu", "--gpu-index", str(card)))
    if message is None:
        assert (code, seen) == (0, [{VISIBLE: str(card), ORDER: "PCI_BUS_ID"}])
    else:
        assert code != 0 and seen == [] and message in capsys.readouterr().err
