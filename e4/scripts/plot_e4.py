"""e4.png：左＝平面（切角輪廓、分區、喇叭、主位、搜尋結果材料），右＝主位 20–300 Hz 低頻（原牆 vs 終點）。

用法：python plot_e4.py <base-views.json> <end-views.json> <endpoint.json> <out.png>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
plt.rcParams["axes.unicode_minus"] = False

base = json.load(open(sys.argv[1]))
end = json.load(open(sys.argv[2]))
report = json.load(open(sys.argv[3]))["report"]
out = sys.argv[4]

surfaces = {row[0]: row for row in report["surfaces"]}
dropped = set(report["dropped_cavities"])


def label(name):
    row = surfaces[name]
    if row[1] is None:
        return "固定"
    thick = round(row[2] * 1000)
    gap = 0 if name in dropped else round(row[3] * 1000, 1)
    return f"{thick} mm＋空腔 {gap:g} mm"


fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1, 1.25]})

# 左：平面
outline = end.get("outline")
if outline:
    pts = [tuple(w["start"]) for w in outline]
    xs = [p[0] for p in pts] + [pts[0][0]]
    ys = [p[1] for p in pts] + [pts[0][1]]
    ax.plot(xs, ys, color="#333", lw=2)
    ax.fill(xs, ys, color="#f2f2f2", zorder=0)
else:
    lx, ly = end["room_m"][0], end["room_m"][1]
    ax.plot([0, lx, lx, 0, 0], [0, 0, ly, ly, 0], color="#333", lw=2)
lx, ly = end["room_m"][0], end["room_m"][1]

searched = "#d9822b"
# x0 前牆：兩欄（y 0–2、2–4），每欄上下兩列
ax.plot([0, 0], [0, 2.0], color=searched, lw=6, solid_capstyle="butt")
ax.plot([0, 0], [2.0, ly], color="#b5651d", lw=6, solid_capstyle="butt")
ax.text(-0.15, 1.1, f"x0 左欄\n下 r0_c0：{label('x0@r0_c0')}\n上 r1_c0：{label('x0@r1_c0')}",
        ha="right", va="center", fontsize=8.5)
ax.text(-0.15, 2.9, f"x0 右欄\n下 r0_c1：{label('x0@r0_c1')}\n上 r1_c1：{label('x0@r1_c1')}",
        ha="right", va="center", fontsize=8.5)
side = lx - (0.8 if outline else 0)
ax.plot([0, side], [0, 0], color=searched, lw=6, solid_capstyle="butt", zorder=1)
ax.plot([0, side], [ly, ly], color=searched, lw=6, solid_capstyle="butt", zorder=1)
ax.text(side / 2, -0.25, f"y0 整面：{label('y0')}", ha="center", va="top", fontsize=9)
ax.text(side / 2, ly + 0.25, f"yL 整面：{label('yL')}", ha="center", va="bottom", fontsize=9)
ax.text(lx + 0.15, ly / 2, "xL 後牆\n固定", ha="left", va="center", fontsize=9)
if outline:
    # 重畫輪廓壓在色條上，切角斜牆清楚
    ax.plot(xs, ys, color="#333", lw=1.2, zorder=2)
    for w in outline:
        if w["wall"] not in ("x0", "xL", "y0", "yL"):
            x0, y0 = w["start"]
            ax.text(x0 - 0.1, y0 + (0.35 if y0 < ly / 2 else -0.5), "切角", fontsize=8, color="#555")

for sid, p in end["speakers"].items():
    ax.plot(p[0], p[1], marker="s", ms=10, color="#1f5fa8")
    ax.text(p[0] + 0.12, p[1], "左喇叭" if sid == "left" else "右喇叭", va="center", fontsize=9, color="#1f5fa8")
primary = end["primary_receiver_id"]
for rid, p in end["receivers"].items():
    if rid == primary:
        ax.plot(p[0], p[1], marker="o", ms=10, color="#c0392b")
        ax.text(p[0] + 0.12, p[1] + 0.12, "主位", fontsize=9, color="#c0392b")
    else:
        ax.plot(p[0], p[1], marker="o", ms=4, color="#c0392b", alpha=0.45)
ax.set_aspect("equal")
ax.set_xlim(-2.4, lx + 0.9)
ax.set_ylim(-0.8, ly + 0.8)
ax.set_xlabel("x（m）")
ax.set_ylabel("y（m）")
ax.yaxis.tick_right()
ax.yaxis.set_label_position("right")
ax.set_title("平面：後兩角切 0.8×0.8 m；橘色＝搜尋面（材料＝玻纖 48K）", fontsize=10.5)
ax.grid(alpha=0.25)


# 右：主位低頻
def seat(views, speaker):
    se = views["seat_energy"]
    f = se["frequencies_hz"]
    for pair in se["pairs"]:
        if pair["speaker_id"] == speaker and pair["receiver_id"] == views["primary_receiver_id"]:
            pts = [(fi, v) for fi, v in zip(f, pair["total_db"]) if 20 <= fi <= 300]
            return [a for a, _ in pts], [b for _, b in pts]
    raise SystemExit(f"找不到 {speaker} 對主位")


colors = {"left": "#1f5fa8", "right": "#c0392b"}
names = {"left": "左喇叭", "right": "右喇叭"}
for sp in ("left", "right"):
    f, b = seat(base, sp)
    _, e = seat(end, sp)
    bx.plot(f, b, color=colors[sp], lw=1.1, ls="--", alpha=0.7, label=f"{names[sp]}・原牆")
    bx.plot(f, e, color=colors[sp], lw=1.8, label=f"{names[sp]}・終點")
bx.axvspan(20, 30, color="#999", alpha=0.12)
bx.text(21, bx.get_ylim()[1], "30 Hz 以下：第三階段搜尋不計分（正式評分仍算 20–300 Hz）", va="top", fontsize=8, color="#666")
bx.set_xscale("log")
bx.set_xlim(20, 300)
bx.set_xticks([20, 30, 50, 80, 100, 150, 200, 300])
bx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
bx.set_xticklabels(["20", "30", "50", "80", "100", "150", "200", "300"])
bx.set_xlabel("頻率（Hz）")
bx.set_ylabel("主位總能量（dB）")
bx.set_title("主位 20–300 Hz：虛線＝原牆、實線＝終點（scheme_cli run 正式評分重算，總能量）", fontsize=10.5)
bx.grid(alpha=0.3, which="both")
bx.legend(fontsize=8.5, loc="lower right")

fig.suptitle("e4 非長方形房（後兩角切角）第三階段：替身＋GPU 搜尋＋CPU 終點", fontsize=12.5)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("寫好", out)
