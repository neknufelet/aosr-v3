"""#1468 六乙 6-25：聲道匹配硬底線旗標在第三階段下降時的用法。

六類評分對「最差聲道差超過硬底線」另立旗標 ``matching_floor_breached``（CPU 排名會淘汰這種方案），
代價與合分照算，所以起點超線的搜尋仍開得了跑、有梯度往外走；這裡只守一件事：
目前位置沒超線時，不接受走進超線的試探點——超線方案不能取代可排名的方案成為搜尋終點。
"""
from __future__ import annotations


def floor_breached(aux: object) -> bool:
    """六類 aux 帶旗標且為真才算超線；低頻控制鏈（沒有六類）一律不算。"""
    categories = getattr(aux, "categories", None)
    flag = getattr(categories, "matching_floor_breached", None)
    return flag is not None and bool(flag)


def crosses_matching_floor(current: object, candidate: object) -> bool:
    """從未超線走進超線為真；原本就超線的位置照舊只比分數。"""
    return floor_breached(candidate) and not floor_breached(current)
