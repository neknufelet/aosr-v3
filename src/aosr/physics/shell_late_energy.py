"""自訂房間（房間殼）的晚期混響：每一格面之間的能量交換，含造型遮擋。

**跟長方體那一路同一套算式。** :mod:`aosr.physics.late_energy` 是六面各切 n×n、中心點形狀因子；
這一支把外殼與造型的每個三角形切成小格（沿最長邊對切到不超過設定長度），形狀因子改用**多點積分**
（每格再切成子三角形、取各自中心），兩點之間被造型擋住的那一對不算。原始形狀因子之後的步驟——
``(I−R)y=E`` 直接解、逐階展開、面積加權平均吸音率的 Eyring
比值、尾巴——呼叫長方體那一支的同一份程式；逐列正規化與雙邊縮放那一段另抄一份（理由見
:func:`normalized_form_factors`），考卷逐位守著兩份一樣。

**看不到任何一格的小格**（例如貼牆板子背後那一塊牆、貼天花板的造型頂面）不跟任何人交換能量，
從交換與平均吸音率裡拿掉，面積記在 ``hidden_area_m2``。

**每間房算一次、每個候選只換吸音率。** :class:`ShellLateGeometry` 只有幾何（分格、形狀因子），
跟材料無關；:func:`solve_shell_late_energy_by_order` 每個候選只吃各圖層的吸音率。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from aosr.config.shell_lane import (
    SHELL_FORM_FACTOR_SPLITS, SHELL_GEOMETRY_TOL_M, SHELL_MAX_LATE_PATCHES, SHELL_PATCH_EDGE_M,
)
from aosr.geometry.room_shell import Vec3
from aosr.geometry.shell_faces import (
    BoolArray, FloatArray, IntArray, Occluders, ShellFaces, segments_blocked, segments_hit_triangles, triangle_areas,
)
from aosr.physics.late_energy import (
    LateEnergyOrderBand,
    LateEnergyOrderResult,
    _eyring_ratio,
    _raw_energy_and_orders,
    _require_some_absorption,
    _tail_energy,
)

# 一次算幾對取樣點的形狀因子核（含遮擋）；只管記憶體，不影響答案。
_SAMPLE_PAIRS_PER_CHUNK = 200_000
# 交換矩陣一次帶幾個頻點進長方體那一支的直接解；只管記憶體（格數² × 頻點數），不影響答案。
_FREQUENCIES_PER_CHUNK = 8
# 雙邊縮放停下來之後，每一列的交換量跟面積最多差多少（相對）還算守恆；平衡得了的房間停在 1e-13 量級，
# 這一格只抓「平衡不了」那種差好幾成的，跟考卷 test_form_factors_keep_reciprocity_and_closure 同一把。
_CLOSURE_GUARD = 1e-9
# 縮放第一圈停下來還沒守恆時最多再走幾步；只管時間，平衡得了的慢收斂案例幾百步內就到。
_EXTRA_BALANCE_STEPS = 5_000


def normalized_form_factors(raw: FloatArray, areas: FloatArray) -> FloatArray:
    """原始形狀因子逐列正規化，再對稱化成交換矩陣並雙邊縮放到列和等於面積（守互易與列和）。

    這一段逐字照 :func:`aosr.physics.late_energy._form_factors` 算完原始值之後的那一半；那一支在
    物理身分的程式摘要裡，抽成共用函式會讓長方體那一路的身分變、老闆存的結果要重跑，所以這裡另抄
    一份，由 ``tests/engine/test_shell_lane.py`` 拿長方體的中心點原始值餵兩邊、逐位比對守著不走樣。
    """
    raw_row_sum = np.sum(raw, axis=1)
    if np.any(raw_row_sum <= 0.0):
        raise ValueError("形狀因子有無法正規化的空列")
    original = raw / raw_row_sum[:, None]
    exchange = areas[:, None] * original
    balanced = (exchange + exchange.T) / 2.0
    deviation = float(np.max(np.abs(np.sum(balanced, axis=1) - areas) / areas))
    while True:
        row_sum = np.sum(balanced, axis=1)
        if np.any(row_sum <= 0.0):
            raise ValueError("交換矩陣有無法平衡的空列")
        scale = np.sqrt(areas / row_sum)
        candidate = balanced * np.multiply.outer(scale, scale)
        candidate_deviation = float(np.max(np.abs(np.sum(candidate, axis=1) - areas) / areas))
        if not candidate_deviation < deviation:
            break
        balanced = candidate
        deviation = candidate_deviation
    # 上面那一圈在「這一步沒變好」就停；平衡得了的房間停在捨入量級。停下來時還差很多（夾縫只靠幾個取樣點跟
    # 房間連著，收斂慢、偶爾一步沒變好），再照同一條式子多走幾步、留最好的那一個（正常房間不走這裡，逐位不變）。
    candidate = balanced
    for _step in range(_EXTRA_BALANCE_STEPS if deviation > _CLOSURE_GUARD else 0):
        row_sum = np.sum(candidate, axis=1)
        candidate = candidate * np.multiply.outer(np.sqrt(areas / row_sum), np.sqrt(areas / row_sum))
        candidate_deviation = float(np.max(np.abs(np.sum(candidate, axis=1) - areas) / areas))
        if candidate_deviation < deviation:
            balanced, deviation = candidate, candidate_deviation
            if deviation <= _CLOSURE_GUARD:
                break
    # 還是對不上（只看得到彼此的兩群格子、面積又不相等，就平衡不了），不准把不守恆的形狀因子默默交出去：
    # 晚期能量會憑空多出或少掉（Astra 補審 #1311-2）。
    if not deviation <= _CLOSURE_GUARD:
        raise ValueError(f"形狀因子平衡不了（列和最多差 {deviation:.2%}）：模型裡可能有只看得到彼此的夾縫，請在 Rhino 檢查")
    return np.asarray(balanced / areas[:, None], dtype=np.float64)


@dataclass(frozen=True)
class ShellLateGeometry:
    """晚期那一路只看幾何的部分：每一格的圖層、面積、中心與交換後的形狀因子。

    ``space_volume_m3`` 只在房間被隔成幾塊、只留聽位那一塊時才有值：那一塊空氣的體積（換算殘響時間要跟留下的
    面積配同一塊）；沒隔開是 None，體積照整間房算。"""

    layers: tuple[str, ...]
    patch_layer: IntArray
    areas: FloatArray
    centroids: FloatArray
    form_factors: FloatArray
    hidden_area_m2: float
    space_volume_m3: float | None = None

    @property
    def patch_count(self) -> int:
        """參與交換的格數。"""
        return int(self.areas.shape[0])

    def layer_areas(self) -> FloatArray:
        """每個圖層參與交換的面積（被蓋住、看不到的不算），順序同 ``layers``。"""
        return np.asarray(np.bincount(self.patch_layer, weights=self.areas, minlength=len(self.layers)),
                          dtype=np.float64)


def split_longest_edge(corners: FloatArray, owners: IntArray, max_edge_m: float) -> tuple[FloatArray, IntArray]:
    """沿最長邊對切，直到每個三角形的最長邊不超過 ``max_edge_m``；頂點順序（法線方向）不變。"""
    if not max_edge_m > 0.0:
        raise ValueError("分格長度必須是正數")
    done_corners: list[FloatArray] = []
    done_owners: list[IntArray] = []
    while len(corners):
        # 第 k 條邊是頂點 k → k+1。
        edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        longest = np.argmax(edges, axis=1)
        short = edges[np.arange(len(corners)), longest] <= max_edge_m
        done_corners.append(corners[short])
        done_owners.append(owners[short])
        long = np.flatnonzero(~short)
        turn = (longest[long, None] + np.arange(3)[None, :]) % 3
        rolled = corners[long[:, None], turn]
        middle = (rolled[:, 0] + rolled[:, 1]) / 2.0
        first = np.stack((rolled[:, 0], middle, rolled[:, 2]), axis=1)
        second = np.stack((middle, rolled[:, 1], rolled[:, 2]), axis=1)
        corners = np.concatenate((first, second))
        owners = np.concatenate((owners[long], owners[long]))
    return np.concatenate(done_corners), np.concatenate(done_owners)


def _midpoint_samples(corners: FloatArray, splits: int) -> FloatArray:
    """每個三角形切成 4^splits 個子三角形（取中點），回 (格數, 4^splits, 3) 的子三角形中心。"""
    pieces = corners[:, None, :, :]
    for _round in range(splits):
        a, b, c = pieces[:, :, 0], pieces[:, :, 1], pieces[:, :, 2]
        ab, bc, ca = (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0
        pieces = np.concatenate((np.stack((a, ab, ca), axis=2), np.stack((ab, b, bc), axis=2),
                                 np.stack((ca, bc, c), axis=2), np.stack((ab, bc, ca), axis=2)), axis=1)
    return np.asarray(pieces.mean(axis=2), dtype=np.float64)


def _blocked_samples(points: FloatArray, a: IntArray, b: IntArray, live: IntArray, pair_box: FloatArray,
                     per_pair: int, planes: tuple[IntArray, IntArray], occluders: Occluders, tol_m: float) -> BoolArray:
    """``live`` 那幾對取樣點的連線被不被擋。

    先用「兩格合起來的外接盒」跟每一組擋的三角形的外接盒比：兩格之間的連線全都在這個盒子裡，
    盒子碰不到的那一組一定擋不到，就不必一條一條比（答案不變、只是快）。兩格自己所在的平面不拿來擋。
    """
    blocked = np.zeros(len(live), dtype=np.bool_)
    pair_of = live // per_pair
    first, second = planes
    for group, box, plane in zip(occluders.groups, occluders.boxes, occluders.planes, strict=True):
        overlap = ((pair_box[:, 0] <= box[1] + tol_m) & (pair_box[:, 1] >= box[0] - tol_m)).all(axis=1)
        test = np.flatnonzero(overlap[pair_of] & ~blocked & (first[pair_of] != plane) & (second[pair_of] != plane))
        if len(test):
            blocked[test] = segments_hit_triangles(points[a[live[test]]], points[b[live[test]]], group, tol_m)
    return blocked


def _merge_labels(labels: IntArray, first: IntArray, second: IntArray) -> IntArray:
    """取樣點連通分塊（每一塊的代表是塊裡最小的序號）：把這幾對看得到彼此的取樣點所在的塊併起來。"""
    left, right = labels[first], labels[second]
    differ = left != right
    if not differ.any():
        return labels
    nodes = np.unique(np.concatenate((left[differ], right[differ])))
    graph = coo_matrix((np.ones(int(differ.sum())), (np.searchsorted(nodes, left[differ]),
                                                     np.searchsorted(nodes, right[differ]))),
                       shape=(len(nodes), len(nodes)))
    count, block = connected_components(graph, directed=False)
    representative = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(representative, block, nodes)
    lookup = np.arange(len(labels), dtype=np.int64)
    lookup[nodes] = representative[block]
    return np.asarray(lookup[labels], dtype=np.int64)


def _raw_form_factors(corners: FloatArray, samples: FloatArray, normals: FloatArray, areas: FloatArray,
                      patch_planes: IntArray, occluders: Occluders, tol_m: float,
                      keep: BoolArray | None = None) -> tuple[FloatArray, BoolArray, IntArray]:
    """多點積分的原始形狀因子：``F_ij ≈ Σ_a Σ_b (1/n)·(A_j/n)·cosθ_a·cosθ_b/(π r²)``，被擋的那一對不算；
    另回每個取樣點有沒有看到任何一格（(格數, n)），用來把格子被蓋住的那一份面積扣掉；
    以及取樣點的連通分塊（攤平，每點一個代表序號）。``keep`` 給了就只算兩端都在裡面的取樣點對。"""
    count, per_patch, _ = samples.shape
    points = samples.reshape(-1, 3)
    owner = np.repeat(np.arange(count), per_patch)
    point_normals = normals[owner]
    weight = np.repeat(areas / per_patch, per_patch) / per_patch
    patch_box = np.stack((corners.min(axis=1), corners.max(axis=1)), axis=1)
    raw = np.zeros((count, count), dtype=np.float64)
    sees = np.zeros(count * per_patch, dtype=np.bool_)
    labels = np.arange(count * per_patch, dtype=np.int64)
    pair_i, pair_j = np.nonzero(normals @ normals.T < 1.0 - 1e-12)
    rows = np.repeat(np.arange(per_patch), per_patch)
    cols = np.tile(np.arange(per_patch), per_patch)
    step = max(1, _SAMPLE_PAIRS_PER_CHUNK // (per_patch * per_patch))
    for begin in range(0, len(pair_i), step):
        pi, pj = pair_i[begin:begin + step], pair_j[begin:begin + step]
        a = (pi[:, None] * per_patch + rows[None, :]).reshape(-1)
        b = (pj[:, None] * per_patch + cols[None, :]).reshape(-1)
        delta = points[b] - points[a]
        r2 = np.einsum("ij,ij->i", delta, delta)
        cos_a = np.einsum("ij,ij->i", point_normals[a], delta)
        cos_b = -np.einsum("ij,ij->i", point_normals[b], delta)
        # cos_a、cos_b 是對方離自己平面的法向距離：兩端都要超過長度容差才算看得到。共平面的兩點（貼牆板背面
        # 跟它背後那面牆）在房間轉個角度後只差捨入，只看正負會把捨入當成看得到（Astra 補審 #1319-1）。
        facing = (cos_a > tol_m) & (cos_b > tol_m)
        kernel = np.where(facing, cos_a * cos_b / np.where(facing, r2 * r2, 1.0), 0.0)
        if keep is not None:
            kernel[~(keep[a] & keep[b])] = 0.0
        live = np.flatnonzero(kernel > 0)
        if occluders.groups and len(live):
            pair_box = np.stack((np.minimum(patch_box[pi, 0], patch_box[pj, 0]),
                                 np.maximum(patch_box[pi, 1], patch_box[pj, 1])), axis=1)
            hidden = _blocked_samples(points, a, b, live, pair_box, per_patch * per_patch,
                                      (patch_planes[pi], patch_planes[pj]), occluders, tol_m)
            kernel[live[hidden]] = 0.0
        seeing = kernel > 0
        sees[a[seeing]] = True
        labels = _merge_labels(labels, a[seeing], b[seeing])
        contribution = (kernel * weight[b] / np.pi).reshape(len(pi), -1).sum(axis=1)
        np.add.at(raw, (pi, pj), contribution)
    return raw, sees.reshape(count, per_patch), labels


def _patch_normals(corners: FloatArray) -> FloatArray:
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return np.asarray(cross / np.linalg.norm(cross, axis=1)[:, None], dtype=np.float64)


# 一個座標存成單精度再讀回來最多差半個最小刻度（相對 2⁻²⁴）；一組點沿法向的高低差是三個座標各自進位的和、兩個點
# 一高一低，所以最多 2·√3·2⁻²⁴ 倍座標大小，取整寫 4·2⁻²⁴（即單精度機器精度的兩倍）。
_SINGLE_PRECISION_SPREAD = 2.0 * float(np.finfo(np.float32).eps)


def _own_normal(points: FloatArray, reference: FloatArray) -> FloatArray:
    """一組點自己擬合出來的平面法向（最小平方，奇異值分解最小的那一軸），朝向跟 ``reference`` 同側。"""
    if len(points) < 3:
        return np.asarray(reference, dtype=np.float64)
    normal = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][-1]
    return np.asarray(normal if float(normal @ reference) >= 0.0 else -normal, dtype=np.float64)


def _merged_flat_groups(faces: ShellFaces, tol_m: float) -> tuple[FloatArray, IntArray]:
    """同一平面、同一材料圖層的三角形拼起來剛好是一個凸多邊形（面積等於凸包，差不到沿邊一條 ``tol_m`` 寬的帶子）
    就換成那個凸多邊形的扇形三角形；拼不成凸多邊形的那一組原樣留著。回（三角形, 每個三角形借哪一個原始三角形
    的平面與圖層）。

    細網格（每面切 64×64 格的長方體）每個三角形都比分格尺寸小，對切不會併，格數就是三角形數、密集矩陣幾十 GB
    （Astra 補審 #1311-4）；併回大面再照分格尺寸切，格數回到正常房間的量級。
    """
    areas = faces.triangle_areas()
    kept: list[FloatArray] = []
    owners: list[IntArray] = []
    keys = faces.plane_of * len(faces.layers) + faces.layer_of
    for key in np.unique(keys):
        members = np.flatnonzero(keys == key)
        group = faces.corners[members]
        points = np.unique(group.reshape(-1, 3), axis=0)
        normal = _own_normal(points, faces.plane_normals[faces.plane_of[members[0]]])
        helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u = np.cross(normal, helper)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        flat = np.stack((points @ u, points @ v), axis=1)
        # 同一個「平面」是匯入時照畫圖誤差（夾角、幾毫米）併的，不一定真的平：3 mm 淺折牆兩半併成一面，凸包的扇形
        # 三角形就從折線前面切過去、跑到緊貼它的板子背後，被封住的板背變成會交換能量的面（Astra 再審 #1480 r2-N1：
        # 改板背材料聽位晚期 0.0759→0.0922）。高低差超過長度容差的那一組不併、原樣留著。高低差照這一組自己擬合的
        # 平面量（匯入的平面是幾個圖層一起平均的，鄰組斜一點點就會把真平的這一組量成不平，Fable 審第 1 點），容差加上
        # 座標存成單精度的進位（Rhino 網格頂點是單精度，離原點 20 m 就有幾 µm，Fable 審第 2 點）。
        depth = points @ normal
        slack = tol_m + _SINGLE_PRECISION_SPREAD * float(np.abs(points).max())
        hull = ConvexHull(flat) if len(members) > 1 and float(depth.max() - depth.min()) <= slack else None
        if hull is None or abs(hull.volume - float(areas[members].sum())) > tol_m * hull.area:
            kept.append(group)
            owners.append(members)
            continue
        ring = points[hull.vertices]
        fan = np.stack((np.repeat(ring[:1], len(ring) - 2, axis=0), ring[1:-1], ring[2:]), axis=1)
        if float(np.cross(fan[0, 1] - fan[0, 0], fan[0, 2] - fan[0, 0]) @ normal) < 0.0:
            fan = fan[:, ::-1]
        kept.append(fan)
        owners.append(np.full(len(fan), members[0], dtype=np.int64))
    return np.concatenate(kept), np.concatenate(owners)


def _late_patches(faces: ShellFaces, patch_edge_m: float, tol_m: float, max_patches: int) -> tuple[FloatArray, IntArray]:
    """分格：每個三角形沿最長邊對切到不超過 ``patch_edge_m``；超過格數上限就先併回大面再切，還超過就停下來。

    最長邊不超過 ``e`` 的三角形面積最多 ``(√3/4)e²``（正三角形），所以總面積除以它是格數的下界；下界就超過上限，
    不必切（200×200 公尺的房間切到一半就記憶體不夠，審查第二輪第 8 條）。"""
    fewest = float(faces.triangle_areas().sum()) / (np.sqrt(3.0) / 4.0 * patch_edge_m ** 2)
    if fewest > max_patches:
        raise ValueError(f"晚期能量至少要切 {int(np.ceil(fewest))} 格，超過上限 {max_patches} 格（記憶體不夠）："
                         "房間太大或分格太細")
    corners, owners = split_longest_edge(faces.corners, np.arange(len(faces.corners), dtype=np.int64), patch_edge_m)
    if len(corners) <= max_patches:
        return corners, owners
    merged, merged_owners = _merged_flat_groups(faces, tol_m)
    corners, owners = split_longest_edge(merged, merged_owners, patch_edge_m)
    if len(corners) > max_patches:
        raise ValueError(f"晚期能量要切 {len(corners)} 格，超過上限 {max_patches} 格（記憶體不夠）："
                         "請在 Rhino 把模型簡化（合併同一面的小三角形）")
    return corners, owners


def _enclosed_volume(points: FloatArray, normals: FloatArray, weights: FloatArray, kept: BoolArray) -> float:
    """留下來那一塊的空氣體積：散度定理 ``V = −⅓ ∮ x·n dA``（法線朝空氣），用取樣點當積分點。

    子三角形中心對一次函數的積分是準的，所以整面都看得到時就是精確值；被蓋住、拿掉的取樣點（板子背面與
    它蓋住的那塊牆）兩兩方向相反，一起拿掉不改體積。

    留下來的取樣點不一定剛好圍成封閉面（隔牆壓在地板某一格中間，地板留下的取樣點跟天花板留下的面積差一點），
    沒封閉時 ``∮ n dA ≠ 0``，答案就跟原點放哪裡有關：整間房平移 100 公尺能算出負體積（Astra 再審 #1480 r1-1）。
    原點改放在留下那一塊取樣點的面積加權中心，答案跟座標系無關；算出來不是正數就停下來說人話。"""
    weight, point, normal = weights[kept], points[kept], normals[kept]
    centre = (weight @ point) / float(weight.sum())
    volume = float(-np.sum(weight * np.einsum("ij,ij->i", point - centre, normal)) / 3.0)
    if not volume > 0.0:
        raise ValueError(f"聽位那一塊空間的體積算出來是 {volume:.3g} m³：模型可能沒有封閉，請在 Rhino 檢查")
    return volume


def _listener_samples(points: FloatArray, normals: FloatArray, planes: IntArray, sees: BoolArray, labels: IntArray,
                      occluders: Occluders, listener: Vec3 | None, tol_m: float) -> BoolArray | None:
    """取樣點互相看得到的連成幾塊；只有一塊回 None（全留），不只一塊就只留聽位看得到的那幾塊。

    房內造型把房間隔成互不相通的幾塊（例如一道封死的隔牆）時，另一側跟聽位這一側不交換能量，全房平均卻把它們
    算進去，隔牆另一側換材料就改到聽位的晚期能量（Astra 補審 #1311-1）。分塊在**取樣點**這一層判：隔牆沒對齊
    格線時，地板同一格的取樣點落在兩側，先按格加總再判就又連起來了（審查第二輪第 1 條）。
    聽位那一塊：從聽位看得到（朝向聽位、連線沒被擋）的取樣點所在的那幾塊。

    給了聽位就一定查它看不看得到：只連成一塊時也要查。聽位被封在一個小到沒有取樣點落進去的角落（封死的角落板），
    看得到彼此的取樣點全在外面、只連成一塊，第一版就跳過檢查、拿外面那一間的牆算聽位的晚期能量，外面牆換材料
    聽位就跟著變（Astra 再審 #1480 r1-2：0.30→0.51）。
    """
    blocks = np.unique(labels[sees])
    if listener is None:
        if len(blocks) <= 1:
            return None
        raise ValueError(f"房間被造型隔成 {len(blocks)} 塊互不相通的空間（例如封死的隔牆），晚期能量要知道聽位在哪一塊")
    point = np.asarray(listener, dtype=np.float64)
    facing = np.flatnonzero(sees & (np.einsum("ij,ij->i", normals, point[None, :] - points) > tol_m))
    blocked = segments_blocked(np.repeat(point[None, :], len(facing), axis=0), points[facing], occluders, tol_m,
                               None, planes[facing])
    reached = np.unique(labels[facing[~blocked]])
    if not len(reached):
        raise ValueError("聽位看不到房間的任何一面（可能被造型封在一個很小的角落裡），算不了晚期能量；"
                         "請在 Rhino 檢查聽位周圍")
    if len(reached) == len(blocks):
        return None
    return np.asarray(np.isin(labels, reached), dtype=np.bool_)


def _flush_partners(corners: FloatArray, solid: BoolArray, tol_m: float) -> list[set[int]]:
    """格子之間的貼面關係：法線相反、小的那個三個頂點都在大的那個平面的容差以內、外接盒碰得到。

    只拿小的頂點量大的平面：大三角形的法線穩，小三角形（6 cm 寬的板條背面）的法線被座標進位一歪，量到幾公尺外的頂點
    就差好幾十微米。容差同 :func:`_merged_flat_groups`：長度容差加上座標存成單精度的進位（Rhino 網格頂點是單精度）。
    貼面一定有一邊是房內造型（外殼自己不會背對背貼著），所以只拿造型的格子（``solid``）去比全部。用切好的格子、不用原始
    三角形：格子數有上限，細網格（每面切 64×64）也已經併回大面再切，逐個比不會變成幾萬乘幾萬。"""
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    normals = np.divide(cross, twice[:, None], out=np.zeros_like(cross), where=twice[:, None] > 0)
    low, high = corners.min(axis=1), corners.max(axis=1)
    reach = np.abs(corners).max(axis=(1, 2))
    partners: list[set[int]] = [set() for _ in range(len(corners))]
    for j in np.flatnonzero(solid).tolist():
        theirs = np.abs(np.einsum("tvk,k->tv", corners - corners[j, 0], normals[j])).max(axis=1)
        mine = np.abs(np.einsum("tvk,tk->tv", corners[j][None, :, :] - corners[:, :1, :], normals)).max(axis=1)
        slack = tol_m + _SINGLE_PRECISION_SPREAD * np.maximum(reach, reach[j])
        flat = np.where(twice >= twice[j], mine, theirs) <= slack
        touch = ((low <= high[j] + slack[:, None]) & (high >= low[j] - slack[:, None])).all(axis=1)
        for k in np.flatnonzero((normals @ normals[j] < 0.0) & flat & touch):
            partners[j].add(int(k))
            partners[int(k)].add(j)
    return partners


def _counter_clockwise(polygon: FloatArray) -> FloatArray:
    """平面座標的多邊形改成逆時針（鞋帶公式帶號面積為正）。"""
    return polygon if _polygon_area(polygon) >= 0.0 else polygon[::-1]


def _polygon_area(polygon: FloatArray) -> float:
    """平面多邊形的帶號面積（鞋帶公式；逆時針為正）。"""
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2.0


def _left_of(polygon: FloatArray, start: FloatArray, end: FloatArray) -> FloatArray:
    """凸多邊形在 start→end 這條有向直線左手邊（含線上）的那一塊。"""
    edge = end - start
    side = edge[0] * (polygon[:, 1] - start[1]) - edge[1] * (polygon[:, 0] - start[0])
    kept: list[FloatArray] = []
    for index in range(len(polygon)):
        before, now = index - 1, index
        if (side[before] >= 0.0) != (side[now] >= 0.0):
            share = side[before] / (side[before] - side[now])
            kept.append(polygon[before] + share * (polygon[now] - polygon[before]))
        if side[now] >= 0.0:
            kept.append(polygon[now])
    return np.array(kept, dtype=np.float64).reshape(-1, 2)


def _clipped(subject: FloatArray, clip: FloatArray) -> FloatArray:
    """兩個逆時針凸多邊形的交集（Sutherland–Hodgman 逐邊裁切：每一條裁切邊只留它左手邊那一側）。"""
    polygon = subject
    for start, end in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        if len(polygon) == 0:
            break
        polygon = _left_of(polygon, start, end)
    return polygon


def _real_piece(polygon: FloatArray, tol_m: float) -> bool:
    """這一塊真的有面積嗎：面積超過「周長 × 長度容差」（比 ``tol_m`` 還窄的帶子是切割的捨入，同
    :func:`_merged_flat_groups` 量凸包差多少的界線）。面積以這一塊自己的第一個頂點為原點算：幾個貼面的角落
    剛好碰在一點時會切出縮成一點的一塊，拿格子的座標算鞋帶公式，捨入就有 1e-17 m² 那麼大、比它的周長還大得多。"""
    if len(polygon) < 3:
        return False
    perimeter = float(np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1).sum())
    return _polygon_area(polygon - polygon[0]) > tol_m * perimeter


def _uncovered_pieces(patch: FloatArray, covers: list[FloatArray], tol_m: float) -> list[FloatArray]:
    """一格扣掉所有貼面之後剩下的那幾塊（每一塊都是凸多邊形）：逐個貼面拿掉，每一塊落在貼面外面的部分照貼面的
    每一條邊切成「這條邊外側、前面幾條邊內側」的凸塊。只留真的有面積的（:func:`_real_piece`）。"""
    pieces = [patch]
    for cover in covers:
        remaining: list[FloatArray] = []
        for piece in pieces:
            rest = piece
            for start, end in zip(cover, np.roll(cover, -1, axis=0), strict=True):
                outside = _left_of(rest, end, start)
                if _real_piece(outside, tol_m):
                    remaining.append(outside)
                rest = _left_of(rest, start, end)
                if len(rest) < 3:
                    break
        pieces = remaining
    return pieces


def _flush_cover(corners: FloatArray, owners: IntArray, samples: FloatArray, areas: FloatArray, shell_triangles: int,
                 tol_m: float) -> tuple[FloatArray, BoolArray, FloatArray]:
    """每一格被貼面那一側蓋住的面積（投影到這一格的平面上算重疊，精確）、每個取樣點在不在蓋住的那一塊裡，
    以及取樣點（只有下面那種格子換過，其餘原樣）。

    同一個貼面物件的格子彼此不重疊，所以逐個加總就是聯集；兩個造型的貼面互相重疊（實體穿插，匯入還沒擋）
    會重複算，最多算到整格。
    取樣點全落在蓋住的那一塊裡、卻還有一塊真的沒被蓋住（寬板之間的窄縫、大板四周露出的一圈）的格子，取樣點改放
    進沒被蓋住的那幾塊的中心：不換的話這一格沒有一個取樣點看得到房間，形狀因子整列是 0，露出來的那一條整條不算
    （#1468 M1：0.44 m 寬板 6 cm 縫算成 4.866、精確 5.136 m²；2 cm 框算成 0）。"""
    partners = _flush_partners(corners, owners >= shell_triangles, tol_m)
    covered = np.zeros(len(corners), dtype=np.float64)
    under = np.zeros(samples.shape[:2], dtype=np.bool_)
    moved = samples.copy()
    for i in range(len(corners)):
        if not partners[i]:
            continue
        normal = _patch_normals(corners[i:i + 1])[0]
        u = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
        u /= np.linalg.norm(u)
        basis = np.stack((u, np.cross(normal, u)), axis=1)
        patch = _counter_clockwise((corners[i] - corners[i, 0]) @ basis)
        points = (samples[i] - corners[i, 0]) @ basis
        covers = [_counter_clockwise((corners[k] - corners[i, 0]) @ basis) for k in sorted(partners[i])]
        for cover in covers:
            covered[i] += _polygon_area(_clipped(cover, patch))
            edges = np.roll(cover, -1, axis=0) - cover
            relative = points[:, None, :] - cover[None, :, :]
            under[i] |= (edges[None, :, 0] * relative[..., 1] - edges[None, :, 1] * relative[..., 0] >= 0.0).all(axis=1)
        covered[i] = min(covered[i], float(areas[i]))
        pieces = _uncovered_pieces(patch, covers, tol_m) if bool(under[i].all()) else []
        if pieces:
            centres = np.array([piece.mean(axis=0) for piece in pieces], dtype=np.float64)
            moved[i] = corners[i, 0] + centres[np.arange(len(moved[i])) % len(centres)] @ basis.T
            under[i] = False
    return covered, under, moved


def _visible_areas(areas: FloatArray, sees: BoolArray, covered: FloatArray, under: BoolArray) -> FloatArray:
    """每一格看得到的面積。沒被貼面蓋住的格照舊用取樣點看得到的比例（逐位不變）；被蓋住的格先精確扣掉蓋住的那一塊，
    剩下的再乘上「沒被蓋住的取樣點裡看得到的比例」（隔牆另一側、封死的角落那類不是貼面造成的看不到）。
    整格取樣點都被蓋住的格子，:func:`_flush_cover` 已經把取樣點挪進露出來的那一條；挪不了（沒有真的露出來）才是 0。"""
    visible = np.asarray(areas * sees.mean(axis=1), dtype=np.float64)
    flush = np.flatnonzero(covered > 0.0)
    open_samples = (~under[flush]).sum(axis=1)
    seeing = (sees[flush] & ~under[flush]).sum(axis=1)
    share = np.divide(seeing, open_samples, out=np.zeros(len(flush), dtype=np.float64), where=open_samples > 0)
    visible[flush] = (areas[flush] - covered[flush]) * share
    return visible


def shell_late_geometry(
    faces: ShellFaces,
    *,
    patch_edge_m: float = SHELL_PATCH_EDGE_M,
    splits: int = SHELL_FORM_FACTOR_SPLITS,
    tol_m: float = SHELL_GEOMETRY_TOL_M,
    listener: Vec3 | None = None,
    max_patches: int = SHELL_MAX_LATE_PATCHES,
) -> ShellLateGeometry:
    """把房間殼切格、算形狀因子（多點積分＋遮擋）；每間房算一次。

    ``listener`` 是聽位：房間被造型隔成互不相通的幾塊時，只留聽位那一塊（別塊的面積算進 ``hidden_area_m2``）；
    隔成幾塊又沒給聽位就停下來說人話。房間沒被隔開時給不給都一樣。
    ``max_patches`` 是格數保險絲（:data:`~aosr.config.shell_lane.SHELL_MAX_LATE_PATCHES`），沒超過時分格跟以前一樣。
    """
    if splits < 0:
        raise ValueError("多點積分的對切輪數不可為負")
    corners, owners = _late_patches(faces, patch_edge_m, tol_m, max_patches)
    areas = triangle_areas(corners)
    normals = _patch_normals(corners)
    # 貼面蓋住多少照投影重疊精確算，不靠取樣點（細板條整排落在取樣點之間就一根都扣不到，審查 #1319-4）；整格取樣點
    # 都被蓋住、卻還露出一條的格子，先把取樣點挪進露出來的那一條再算形狀因子（#1468 M1）。
    covered, under, samples = _flush_cover(corners, owners, _midpoint_samples(corners, splits), areas,
                                           faces.shell_triangles, tol_m)
    planes = faces.plane_of[owners]
    raw, sees, labels = _raw_form_factors(corners, samples, normals, areas, planes, faces.occluders, tol_m)
    per_patch = samples.shape[1]
    points = samples.reshape(-1, 3)
    keep = _listener_samples(points, np.repeat(normals, per_patch, axis=0), np.repeat(planes, per_patch),
                             sees.reshape(-1), labels, faces.occluders, listener, tol_m)
    volume = None
    if keep is not None:
        # 隔成幾塊：只留聽位那一塊的取樣點重算一次（沒隔開的房間不走這裡，答案逐位不變）。
        raw, sees, _labels = _raw_form_factors(corners, samples, normals, areas, planes, faces.occluders, tol_m, keep)
        volume = _enclosed_volume(points, np.repeat(normals, per_patch, axis=0),
                                  np.repeat(areas / per_patch, per_patch), sees.reshape(-1))
    # 一格只算看得到的那一份面積：貼牆的板子只蓋住半格，被蓋住的那半格不算進吸音與交換。
    visible_areas = _visible_areas(areas, sees, covered, under)
    seen = (raw.sum(axis=1) > 0.0) & (visible_areas > 0.0)
    hidden = float(areas.sum() - visible_areas[seen].sum())
    raw = raw[np.ix_(seen, seen)]
    kept_areas = visible_areas[seen]
    return ShellLateGeometry(
        layers=faces.layers,
        patch_layer=np.asarray(faces.layer_of[owners[seen]], dtype=np.int64),
        areas=kept_areas,
        centroids=np.asarray(corners[seen].mean(axis=1), dtype=np.float64),
        form_factors=normalized_form_factors(raw, kept_areas),
        hidden_area_m2=hidden,
        space_volume_m3=volume,
    )


def solve_shell_late_energy_by_order(
    geometry: ShellLateGeometry,
    absorption: NDArray[np.float64],
    frequencies_hz: tuple[float, ...],
    *,
    max_order: int,
) -> LateEnergyOrderResult:
    """各圖層的無規入射吸音率（圖層數 × 頻點數）→ 逐階晚期能量（同長方體那一支的型別與算式）。"""
    if max_order < 1:
        raise ValueError(f"max_order 必須至少是 1，收到 {max_order}")
    if absorption.shape != (len(geometry.layers), len(frequencies_hz)):
        raise ValueError("吸音率表要是（材料圖層數 × 頻點數）")
    if not np.isfinite(absorption).all() or bool(((absorption < 0) | (absorption > 1)).any()):
        raise ValueError("無規入射吸音率必須有限且落在 [0,1]")
    alpha_patch = absorption[geometry.patch_layer]
    _require_some_absorption(alpha_patch, frequencies_hz)
    totals: list[FloatArray] = []
    orders: list[FloatArray] = []
    for begin in range(0, len(frequencies_hz), _FREQUENCIES_PER_CHUNK):
        chunk = alpha_patch[:, begin:begin + _FREQUENCIES_PER_CHUNK]
        transfer = np.asarray((1.0 - chunk)[:, None, :] * geometry.form_factors[:, :, None], dtype=np.float64)
        total, by_order = _raw_energy_and_orders(transfer, geometry.areas, max_order)
        totals.append(total)
        orders.append(by_order)
    raw_total, raw_by_order = np.concatenate(totals), np.concatenate(orders)
    alpha_bar = geometry.areas @ alpha_patch / float(geometry.areas.sum())
    bands = []
    for index, frequency in enumerate(frequencies_hz):
        ratio = _eyring_ratio(float(alpha_bar[index]))
        total_energy = float(raw_total[index]) * ratio
        by_order_energy = tuple(float(value) * ratio for value in raw_by_order[index])
        bands.append(LateEnergyOrderBand(
            frequency_hz=frequency,
            energy_by_order=by_order_energy,
            tail_energy=_tail_energy(total_energy, by_order_energy, frequency),
            late_reverberant_energy=total_energy,
        ))
    return LateEnergyOrderResult(max_order=max_order, bands=tuple(bands))
