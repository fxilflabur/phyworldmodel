import json
from pathlib import Path

import numpy as np

from ..physon_data.kimi_client import KimiClient


ROLES = ["structural", "elastic", "damper", "neutral"]


def compile_prior_packs(out_path, count=12, nodes=16):
    client = KimiClient()
    prompt = (
        "你是物理世界模型的先验知识编译器。请输出严格JSON对象，包含 packs 数组，"
        f"生成 {count} 个用于 {nodes} 体素基础连接图实验的先验包。"
        f"每个包字段：name（英文短名）、description（中文20字内）、node_roles（长度{nodes}的数组，元素只能是 structural、elastic、damper、neutral）、prior_confidence（长度{nodes}的0到0.95数组）。"
        "structural 表示较硬结构体，elastic 表示弹性体，damper 表示阻尼吸收体，neutral 表示普通体。"
        "让各包有物理结构差异，不要写精确坐标或精确刚度。只输出JSON。"
    )
    result = client.chat_json([{"role": "user", "content": prompt}], max_tokens=9000, reasoning_effort="low")
    items = result["data"].get("packs", [])
    packs = []
    for item in items:
        try:
            roles = item["node_roles"]
            conf = [float(x) for x in item["prior_confidence"]]
            if len(roles) != nodes or len(conf) != nodes or any(r not in ROLES for r in roles):
                continue
            packs.append({
                "name": str(item["name"])[:40],
                "description": str(item["description"])[:80],
                "node_roles": [ROLES.index(r) for r in roles],
                "prior_confidence": [max(0.05, min(0.95, x)) for x in conf],
                "source": "k3.2-flash",
            })
        except (KeyError, TypeError, ValueError):
            continue
    fallback = 0
    while len(packs) < count:
        rng = np.random.default_rng(4000 + fallback)
        packs.append({
            "name": f"program_prior_{fallback}",
            "description": "程序兜底先验包",
            "node_roles": rng.integers(0, 4, size=nodes).tolist(),
            "prior_confidence": [0.5] * nodes,
            "source": "program_fallback",
        })
        fallback += 1
    packs = packs[:count]
    Path(out_path).write_text(json.dumps({"packs": packs, "usage": result["usage"], "fallback_count": fallback}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PRIOR_PACKS {len(packs)} fallback={fallback}")
    return packs
