"""D5 t07 — 클래스가 TARGET인 물체만 남긴다. 2_pick_target.py 빈칸 2와 같다.

실행: python t07_choose_target.py
"""

TARGET = 1
objects = [
    {"label": 1, "score": 0.99},
    {"label": 2, "score": 0.98},
    {"label": 3, "score": 0.97},
    {"label": 1, "score": 0.90},
    {"label": 2, "score": 0.88},
]

# TODO(빈칸): 클래스 번호 o["label"]가 TARGET과 같은 물체만 남기는 조건을 쓴다. [o for o in objects if …]의 … 자리에 들어가는 조건식이다.
candidates = [o for o in objects if o["label"] == TARGET]
print("후보 수:", len(candidates))
print("후보 점수:", [o["score"] for o in candidates])
