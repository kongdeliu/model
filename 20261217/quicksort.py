"""快速排序 (Quick Sort) 的几种实现。

快速排序是分治算法：
1. 选一个基准值 (pivot)；
2. 把数组划分成「小于基准」和「大于基准」两部分；
3. 对两部分递归排序，再拼接起来。

平均时间复杂度 O(n log n)，最坏 O(n^2)，空间复杂度 O(log n) ~ O(n)。
"""

from typing import Any, List


def quicksort(nums: List[Any]) -> List[Any]:
    """经典写法：返回新列表，不修改原列表。代码最直观，但额外占用 O(n log n) 空间。"""
    if len(nums) <= 1:
        return nums[:]

    pivot = nums[len(nums) // 2]
    left = [x for x in nums if x < pivot]
    middle = [x for x in nums if x == pivot]
    right = [x for x in nums if x > pivot]

    return quicksort(left) + middle + quicksort(right)


def quicksort_inplace(nums: List[Any], low: int = 0, high: int = None) -> List[Any]:
    """原地排序：直接修改传入的列表并返回它，空间复杂度 O(log n)。"""
    if high is None:
        high = len(nums) - 1

    if low < high:
        pivot_index = _partition(nums, low, high)
        quicksort_inplace(nums, low, pivot_index - 1)
        quicksort_inplace(nums, pivot_index + 1, high)

    return nums


def _partition(nums: List[Any], low: int, high: int) -> int:
    """以 nums[high] 为基准，把小于基准的元素放到左边，返回基准最终所在的下标。"""
    pivot = nums[high]
    i = low - 1  # i 指向「小于基准」区域的最后一个元素

    for j in range(low, high):
        if nums[j] <= pivot:
            i += 1
            nums[i], nums[j] = nums[j], nums[i]

    # 把基准换到分界位置上
    nums[i + 1], nums[high] = nums[high], nums[i + 1]
    return i + 1


def _self_test() -> None:
    import random

    cases = [
        [],
        [1],
        [2, 1],
        [3, 3, 3],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [3, 2, -1, 0, 2, 7, 100, -50],
        ["banana", "apple", "cherry"],
    ]

    for case in cases:
        expected = sorted(case)
        assert quicksort(case) == expected, f"quicksort 失败: {case}"
        assert quicksort_inplace(list(case)) == expected, f"quicksort_inplace 失败: {case}"

    for _ in range(200):
        data = [random.randint(-100, 100) for _ in range(random.randint(0, 50))]
        assert quicksort(data) == sorted(data)
        assert quicksort_inplace(data[:]) == sorted(data)

    print("所有测试通过 ✅")


if __name__ == "__main__":
    demo = [5, 3, 8, 4, 2, 7, 1, 10]
    print("原数组:", demo)
    print("排序后:", quicksort(demo))

    _self_test()
