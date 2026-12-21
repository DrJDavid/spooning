"""Reference functions for the bug-repair family.

Each entry is a correct function plus test cases. Bugs are injected by AST
mutation in ``bug_repair.py``. Functions are 10 to 25 lines so prompt length
stays roughly flat; the cost driver is the bugs, not the size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RefFunc:
    name: str
    doc: str
    source: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]  # ((args...), expected)


BANK: tuple[RefFunc, ...] = (
    RefFunc(
        "binary_search",
        "Return the index of target in the sorted list xs, or -1 if absent.",
        '''def binary_search(xs, target):
    lo = 0
    hi = len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
        (
            (([1, 3, 5, 7, 9], 7), 3),
            (([1, 3, 5, 7, 9], 1), 0),
            (([1, 3, 5, 7, 9], 9), 4),
            (([1, 3, 5, 7, 9], 4), -1),
            (([], 4), -1),
            (([2], 2), 0),
            (([2, 4], 4), 1),
            (([2, 4, 6, 8, 10, 12], 2), 0),
        ),
    ),
    RefFunc(
        "merge_intervals",
        "Merge overlapping closed intervals [a, b]; return them sorted by start.",
        '''def merge_intervals(intervals):
    if not intervals:
        return []
    items = sorted(intervals, key=lambda p: p[0])
    merged = [list(items[0])]
    for start, end in items[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged
''',
        (
            (([[1, 3], [2, 6], [8, 10]],), [[1, 6], [8, 10]]),
            (([[1, 4], [4, 5]],), [[1, 5]]),
            (([],), []),
            (([[5, 7], [1, 2]],), [[1, 2], [5, 7]]),
            (([[1, 10], [2, 3], [4, 5]],), [[1, 10]]),
            (([[1, 2]],), [[1, 2]]),
            (([[3, 4], [1, 2], [2, 3]],), [[1, 4]]),
        ),
    ),
    RefFunc(
        "run_length_encode",
        "Run-length encode a string: 'aaab' -> [('a', 3), ('b', 1)].",
        '''def run_length_encode(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append((s[i], j - i))
        i = j
    return out
''',
        (
            (("aaab",), [("a", 3), ("b", 1)]),
            (("",), []),
            (("abc",), [("a", 1), ("b", 1), ("c", 1)]),
            (("zzzz",), [("z", 4)]),
            (("aabbaa",), [("a", 2), ("b", 2), ("a", 2)]),
            (("x",), [("x", 1)]),
        ),
    ),
    RefFunc(
        "is_balanced",
        "Return True if every bracket in s ((), [], {}) is properly matched.",
        '''def is_balanced(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0
''',
        (
            (("([]{})",), True),
            (("([)]",), False),
            (("",), True),
            (("((",), False),
            (("a(b)c",), True),
            (("}",), False),
            (("{[()()]}",), True),
            (("(()",), False),
        ),
    ),
    RefFunc(
        "moving_average",
        "Return the list of averages of each window of k consecutive values.",
        '''def moving_average(xs, k):
    if k <= 0 or k > len(xs):
        return []
    total = sum(xs[:k])
    out = [total / k]
    for i in range(k, len(xs)):
        total += xs[i] - xs[i - k]
        out.append(total / k)
    return out
''',
        (
            (([1, 2, 3, 4, 5], 2), [1.5, 2.5, 3.5, 4.5]),
            (([1, 2, 3], 3), [2.0]),
            (([1, 2, 3], 4), []),
            (([4, 4, 4, 4], 1), [4.0, 4.0, 4.0, 4.0]),
            (([10, 0, 10, 0], 2), [5.0, 5.0, 5.0]),
            (([1, 2], 0), []),
        ),
    ),
    RefFunc(
        "longest_common_prefix",
        "Return the longest string that is a prefix of every word.",
        '''def longest_common_prefix(words):
    if not words:
        return ""
    prefix = words[0]
    for w in words[1:]:
        i = 0
        while i < len(prefix) and i < len(w) and prefix[i] == w[i]:
            i += 1
        prefix = prefix[:i]
        if prefix == "":
            break
    return prefix
''',
        (
            ((["flower", "flow", "flight"],), "fl"),
            ((["dog", "racecar"],), ""),
            (([],), ""),
            ((["same", "same"],), "same"),
            ((["ab", "abc", "abcd"],), "ab"),
            ((["x"],), "x"),
        ),
    ),
    RefFunc(
        "count_inversions",
        "Count pairs i < j with xs[i] > xs[j].",
        '''def count_inversions(xs):
    count = 0
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[i] > xs[j]:
                count += 1
    return count
''',
        (
            (([1, 2, 3],), 0),
            (([3, 2, 1],), 3),
            (([2, 4, 1, 3, 5],), 3),
            (([],), 0),
            (([1, 1, 1],), 0),
            (([5, 1, 4, 2],), 4),
        ),
    ),
    RefFunc(
        "roman_to_int",
        "Convert a Roman numeral (I, V, X, L, C, D, M) to an integer.",
        '''def roman_to_int(s):
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i in range(len(s)):
        v = values[s[i]]
        if i + 1 < len(s) and values[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
''',
        (
            (("III",), 3),
            (("IV",), 4),
            (("IX",), 9),
            (("LVIII",), 58),
            (("MCMXCIV",), 1994),
            (("XL",), 40),
            (("M",), 1000),
        ),
    ),
    RefFunc(
        "pascal_row",
        "Return row n (0-indexed) of Pascal's triangle.",
        '''def pascal_row(n):
    row = [1]
    for _ in range(n):
        nxt = [1]
        for i in range(1, len(row)):
            nxt.append(row[i - 1] + row[i])
        nxt.append(1)
        row = nxt
    return row
''',
        (
            ((0,), [1]),
            ((1,), [1, 1]),
            ((2,), [1, 2, 1]),
            ((4,), [1, 4, 6, 4, 1]),
            ((5,), [1, 5, 10, 10, 5, 1]),
        ),
    ),
    RefFunc(
        "top_k_words",
        "Return the k most frequent words, ties broken alphabetically.",
        '''def top_k_words(text, k):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:k]]
''',
        (
            (("a b a c b a", 2), ["a", "b"]),
            (("x y z", 2), ["x", "y"]),
            (("", 3), []),
            (("Dog dog cat", 1), ["dog"]),
            (("b a b a c", 3), ["a", "b", "c"]),
            (("one", 5), ["one"]),
        ),
    ),
    RefFunc(
        "rotate_right",
        "Rotate list xs right by k positions.",
        '''def rotate_right(xs, k):
    n = len(xs)
    if n == 0:
        return []
    k = k % n
    if k == 0:
        return list(xs)
    return xs[n - k:] + xs[:n - k]
''',
        (
            (([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]),
            (([1, 2, 3], 0), [1, 2, 3]),
            (([1, 2, 3], 3), [1, 2, 3]),
            (([1, 2, 3], 4), [3, 1, 2]),
            (([], 7), []),
            (([9], 5), [9]),
        ),
    ),
    RefFunc(
        "second_largest",
        "Return the second largest distinct value, or None if there is none.",
        '''def second_largest(xs):
    first = None
    second = None
    for x in xs:
        if first is None or x > first:
            if first is not None:
                second = first
            first = x
        elif x != first and (second is None or x > second):
            second = x
    return second
''',
        (
            (([3, 1, 2],), 2),
            (([5, 5, 4],), 4),
            (([7],), None),
            (([],), None),
            (([2, 2, 2],), None),
            (([1, 9, 8, 9],), 8),
            (([-1, -5, -3],), -3),
        ),
    ),
)
