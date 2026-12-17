"""Report figures for docs/team1_report.md (analysis only: the agent never reads maps/).

Background = flyable voxels of maps/rescue_easy (the simulator's truth) projected to the floor plan (grey).
Trajectories = true positions logged by tools/team1_trace.py --csv (docs/team1_evidence/tr*.csv).
    python tools/team1_figs.py          -> docs/team1_figs/*.png
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(REPO, "docs", "team1_evidence")
OUT = os.path.join(REPO, "docs", "team1_figs")
os.makedirs(OUT, exist_ok=True)
RES, OFF = 0.5, 1 << 20
SURV = np.array([150.0, -237.3, 20.0])     # printed by the run log ("true [...]")
FAIL, OK, GIVEN = "#d1495b", "#2e86ab", "#e09f3e"


def load_cave():
    keys = np.load(os.path.join(REPO, "maps", "rescue_easy", "flyable_30cm.npz"))["keys"]
    idx = np.stack([(keys >> 42) - OFF, ((keys >> 21) & 0x1FFFFF) - OFF, (keys & 0x1FFFFF) - OFF], -1)
    return idx[:, :2], idx[:, 2]


IJ, K = load_cave()
PLAN = np.unique(IJ, axis=0)


def traj(name):
    with open(os.path.join(HERE, name)) as f:
        r = list(csv.DictReader(f))
    t = np.array([float(a["t"]) for a in r]); p = np.array([[float(a["tx"]), float(a["ty"]), float(a["tz"])] for a in r])
    mode = np.array([a["mode"] for a in r])
    return t, p, mode


def plan(ax, box=None):
    i0, j0 = PLAN.min(0); g = np.zeros(tuple(PLAN.max(0) - PLAN.min(0) + 1), bool)
    g[PLAN[:, 0] - i0, PLAN[:, 1] - j0] = True
    ax.imshow(np.where(g.T, 1.0, np.nan), origin="lower", cmap="Greys", vmin=0, vmax=4, interpolation="nearest",
              extent=(i0 * RES, (g.shape[0] + i0) * RES, j0 * RES, (g.shape[1] + j0) * RES))
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    if box: ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])


def marks(ax, given=None, sphere=True):
    if given is not None:
        if sphere:
            ax.add_patch(Circle(given[:2], 20, fill=False, ls="--", ec=GIVEN, lw=1.4, label="주어진 위치의 20 m 구 (평면)"))
        ax.plot(*given[:2], "+", c=GIVEN, ms=12, mew=2, label="주어진 목표 위치")
    ax.plot(*SURV[:2], "*", c="k", ms=14, label="실제 생존자")


def path(ax, p, c, label, lw=1.1, alpha=.9):
    ax.plot(p[:, 0], p[:, 1], c=c, lw=lw, alpha=alpha, label=label)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=130); plt.close(fig); print("wrote", name)


def fig_overview():
    t, p, mode = traj("tr55std_s0.csv")
    fig, ax = plt.subplots(figsize=(9, 7.2))
    plan(ax)
    ret = np.isin(mode, ["return", "home", "land", "landing", "gps_home"])
    ex = ~ret
    ax.plot(p[ex, 0], p[ex, 1], c=FAIL, lw=1.2, label="탐사 (이륙 → 구조)")
    ax.plot(p[ret, 0], p[ret, 1], c=OK, lw=1.2, label="귀환 (구조 → 착륙)")
    ax.plot(0, 0, "s", c="k", ms=8, label="기지")
    marks(ax)
    ax.set_ylim(-255, 210)
    ax.set_title("기본 과제 시드 0, v19r55: 비행 궤적 평면도 (회색 = 동굴의 비행 가능 공간)")
    ax.legend(loc="lower left", fontsize=9)
    save(fig, "fig1_overview_std_s0.png")


def fig_sphere(seed, fail_csv, fail_lbl, ok_csv, ok_lbl, given, box, name, title, t_cut=None):
    tf, pf, _ = traj(fail_csv); to, po, mo = traj(ok_csv)
    if t_cut: pf = pf[tf <= t_cut]
    # the successful run: up to the rescue (start of return)
    ret = np.flatnonzero(np.isin(mo, ["return", "home", "land", "landing", "gps_home"]))
    po_ex = po[: ret[0]] if len(ret) else po
    fig, ax = plt.subplots(figsize=(8.6, 7))
    plan(ax, box)
    path(ax, pf, FAIL, fail_lbl, lw=0.9, alpha=.75)
    path(ax, po_ex, OK, ok_lbl, lw=1.6)
    marks(ax, np.asarray(given))
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=.92)
    save(fig, name)


def fig_s58():
    tf, pf, _ = traj("tr42te_s58.csv"); to, po, mo = traj("tr55te_s58.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    box = (95, 175, -242, -140)
    plan(ax, box)
    path(ax, pf[tf >= 250], FAIL, "v19r42 (t ≥ 250 s, 406 s 코스 이탈)", lw=1.0)
    ret = np.flatnonzero(np.isin(mo, ["return", "home", "land", "landing", "gps_home"]))
    path(ax, po[: ret[0]] if len(ret) else po, OK, "v19r55 (이륙 → 구조)", lw=1.4)
    ax.plot(*pf[-1, :2], "x", c=FAIL, ms=13, mew=3, label="코스 이탈 지점")
    marks(ax, np.array([154.4, -217.8, 18.8]), sphere=False)
    ax.set_title("평면도 (수직 갱도 아래)")
    ax.legend(loc="lower left", fontsize=8)
    # agent's own map estimate of open air above it (probe58.txt, v19r42 frontier probe, 1 s apart)
    au = []
    for line in open(os.path.join(HERE, "probe58.txt"), encoding="utf-8", errors="replace"):
        if line.startswith("t ") and "air_up" in line:
            w = line.split(); au.append((float(w[1]), float(w[w.index("air_up") + 1])))
    au = np.array(au)
    sel = tf >= 380
    bx.plot(tf[sel], pf[sel, 2], c=FAIL, lw=1.6, label="v19r42 드론 고도 (실제)")
    bx.plot(au[:, 0], au[:, 1], "o-", c="#6a4c93", ms=4, lw=1.2, label="v19r42가 지도에서 본 '위로 빈 높이'")
    bx.axhline(26, c="#6a4c93", ls="--", lw=1); bx.text(381, 26.5, "v19r42 상승 기준 26 m (넘어야 올라감)", fontsize=8.5, color="#6a4c93")
    bx.axhline(22, c=OK, ls="--", lw=1.2); bx.text(381, 20.6, "v19r55 상승 기준 22 m", fontsize=8.5, color=OK)
    bx.axvline(405.8, c="k", lw=1); bx.text(404.5, 12, "405.8 s\n코스 이탈", ha="right", fontsize=9)
    bx.set_xlim(380, 408); bx.set_ylim(0, 30)
    bx.set_xlabel("시간 t (s)"); bx.set_ylabel("m")
    bx.set_title("갱도 아래로 들어간 뒤: 위로 빈 높이 23–24.5 m < 기준 26 m → 상승 안 함")
    bx.legend(loc="center left", fontsize=8.5); bx.grid(alpha=.3)
    fig.suptitle("도전 시드 58: v19r42는 갱도 아래로 내려가 코스 이탈, v19r55는 상승 기준 22 m로 미리 올라감", fontsize=11.5)
    save(fig, "fig3_te58_out_of_course.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["overview", "s50", "s12", "s24", "s58"]
    BOX = (85, 180, -255, -125)
    if "overview" in which and os.path.exists(os.path.join(HERE, "tr55std_s0.csv")): fig_overview()
    if "s50" in which:
        fig_sphere(50, "tr42te_s50.csv", "v19r42 (750 s까지 못 찾고 귀환)", "tr55te_s50.csv", "v19r55 (이륙 → 구조)",
                   [152.6, -217.8, 23.4], BOX, "fig2_te50_sphere_trap.png",
                   "도전 시드 50: v19r42는 구면에 걸친 북쪽 방만 돌았고, 구 안쪽 남쪽 통로를 고르지 않음", t_cut=750)
    if "s12" in which:
        fig_sphere(12, "tr51te_s12.csv", "v19r51 (750 s까지 못 찾고 귀환)", "tr55te_s12.csv", "v19r55 (이륙 → 구조)",
                   [151.4, -219.1, 28.3], BOX, "fig4_te12_chamber_loop.png",
                   "도전 시드 12: 구 안쪽 비용 1/3(v19r51)로는 북쪽 방을 벗어나지 못함, 0(v19r55)이면 통과", t_cut=750)
    if "s24" in which and os.path.exists(os.path.join(HERE, "tr55te_s24.csv")):
        fig_sphere(24, "tr52te_s24.csv", "v19r52 (머문 시간 벌점, 750 s까지 못 찾음)", "tr55te_s24.csv", "v19r55 (이륙 → 구조)",
                   [131.3, -241.0, 14.0], BOX, "fig5_te24_dwell_penalty.png",
                   "도전 시드 24: 머문 시간 벌점(v19r52)이 방 출구까지 막아 드론이 북쪽으로 떠남", t_cut=750)
    if "s58" in which: fig_s58()
