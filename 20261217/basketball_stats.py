"""投篮数据统计器：记录每次出手的结果，算出命中率、连中等数据。

用法（直接运行本文件即可看到演示）：
    python basketball_stats.py

也可以在代码里当模块用：
    from basketball_stats import ShootingRecord
    rec = ShootingRecord()
    rec.shoot("三分", True)     # 三分命中
    rec.shoot("两分", False)    # 两分不中
    print(rec.summary())
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Shot:
    """一次出手：区域 + 是否命中。"""

    zone: str
    made: bool


@dataclass
class ZoneStats:
    """某个区域的命中情况。"""

    made: int = 0
    attempts: int = 0

    @property
    def percentage(self) -> float:
        """命中率，0.0 ~ 1.0；没出手时返回 0.0。"""
        return self.made / self.attempts if self.attempts else 0.0


@dataclass
class ShootingRecord:
    """一个人的全部出手记录。"""

    shots: List[Shot] = field(default_factory=list)

    def shoot(self, zone: str, made: bool) -> None:
        """记录一次出手。"""
        self.shots.append(Shot(zone=zone, made=made))

    @property
    def attempts(self) -> int:
        return len(self.shots)

    @property
    def made(self) -> int:
        return sum(1 for s in self.shots if s.made)

    @property
    def percentage(self) -> float:
        return self.made / self.attempts if self.attempts else 0.0

    @property
    def current_streak(self) -> int:
        """当前连续命中数：从最后一次出手往前数，遇到不中就停。"""
        streak = 0
        for shot in reversed(self.shots):
            if not shot.made:
                break
            streak += 1
        return streak

    @property
    def best_streak(self) -> int:
        """全场最长连中。"""
        best = streak = 0
        for shot in self.shots:
            streak = streak + 1 if shot.made else 0
            best = max(best, streak)
        return best

    def by_zone(self) -> Dict[str, ZoneStats]:
        """按区域分组统计。"""
        stats: Dict[str, ZoneStats] = {}
        for shot in self.shots:
            item = stats.setdefault(shot.zone, ZoneStats())
            item.attempts += 1
            if shot.made:
                item.made += 1
        return stats

    def hot_zone(self) -> str:
        """命中率最高的区域（出手次数相同的情况下优先选出手多的那个）。"""
        zones = self.by_zone()
        if not zones:
            return "还没有出手记录"
        return max(zones.items(), key=lambda kv: (kv[1].percentage, kv[1].attempts))[0]

    def summary(self) -> str:
        """生成一段可读的战报。"""
        if not self.attempts:
            return "还没有出手记录"

        lines = [
            f"出手 {self.attempts} 次，命中 {self.made} 次，命中率 {self.percentage:.1%}",
            f"当前连中 {self.current_streak} 球，最长连中 {self.best_streak} 球",
            "分区域表现：",
        ]
        for zone, st in sorted(self.by_zone().items(), key=lambda kv: -kv[1].attempts):
            lines.append(f"  - {zone}: {st.made}/{st.attempts} ({st.percentage:.1%})")
        lines.append(f"最准的区域：{self.hot_zone()}")
        return "\n".join(lines)


def _self_test() -> None:
    # 空记录不炸
    empty = ShootingRecord()
    assert empty.attempts == 0 and empty.percentage == 0.0
    assert empty.current_streak == 0 and empty.best_streak == 0

    rec = ShootingRecord()
    results = [
        ("三分", True), ("三分", True), ("两分", False),
        ("两分", True), ("两分", True), ("两分", True), ("篮下", False),
    ]
    for zone, made in results:
        rec.shoot(zone, made)

    assert rec.attempts == 7
    assert rec.made == 5
    assert abs(rec.percentage - 5 / 7) < 1e-9
    assert rec.current_streak == 0          # 最后一球没进
    assert rec.best_streak == 3             # 两分连续进 3 个

    zone = rec.by_zone()
    assert (zone["三分"].made, zone["三分"].attempts) == (2, 2)
    assert (zone["两分"].made, zone["两分"].attempts) == (3, 4)
    assert zone["三分"].percentage == 1.0
    assert rec.hot_zone() == "三分"

    # 连中在最后的情况
    rec.shoot("篮下", True)
    assert rec.current_streak == 1 and rec.best_streak == 3

    print("所有测试通过")


def _demo() -> None:
    rec = ShootingRecord()
    sample = [
        ("三分", True), ("三分", False), ("中投", True), ("中投", True),
        ("中投", True), ("篮下", True), ("三分", True), ("篮下", False),
    ]
    for zone, made in sample:
        rec.shoot(zone, made)
    print(rec.summary())


if __name__ == "__main__":
    _self_test()
    print()
    _demo()
