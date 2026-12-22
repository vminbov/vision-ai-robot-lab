"""D5 t10 — 클래스 우선순위로 집을 순서를 정한다. 5_pick_order.py 빈칸과 같은 줄이다.

실행: python t10_pick_order.py
"""

ORDER = [2, 1, 3]  # 집는 순서: 클래스 번호. 앞에 있는 클래스부터 집는다. 목록에 없는 클래스는 집지 않는다
objects = [
    {"label": 1, "score": 0.99},
    {"label": 2, "score": 0.98},
    {"label": 3, "score": 0.97},
    {"label": 1, "score": 0.90},
    {"label": 2, "score": 0.88},
    {"label": 4, "score": 0.95},
]

todo = [o for o in objects if o["label"] in ORDER]
# TODO(빈칸): 정렬 기준을 튜플로 쓴다. 첫째는 ORDER 안에서 클래스의 자리 ORDER.index(o["label"]), 둘째는 점수가 높을수록 앞이 되게 -o["score"].
todo.sort(key=lambda o: (ORDER.index(o["label"]), -o["score"]))
print("집는 순서:", [(o["label"], o["score"]) for o in todo])
