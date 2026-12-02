"""Sanity test of the drawing->features->prediction path using synthetic mouse-like strokes.
(Synthetic strokes are NOT human handwriting; result is a pipeline check, not a model metric.)"""
import sys, os, math, json
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.prediction import load_artifacts, canvas_to_features, predict_digit

S = {0:[[(150+70*math.cos(t/24*2*math.pi),150+95*math.sin(t/24*2*math.pi)) for t in range(25)]],
 1:[[(120,90),(150,60),(150,240)]], 2:[[(80,100),(110,60),(170,60),(210,100),(190,150),(80,240),(220,240)]],
 3:[[(90,70),(200,70),(140,150),(210,190),(190,240),(90,240)]], 4:[[(180,60),(80,170),(220,170)],[(180,60),(180,250)]],
 5:[[(210,60),(100,60),(90,140),(180,130),(215,190),(180,245),(90,230)]],
 6:[[(190,60),(100,130),(85,200),(130,245),(190,230),(200,180),(150,150),(95,175)]], 7:[[(90,70),(210,70),(140,240)]],
 8:[[(150,150),(100,110),(120,60),(180,60),(200,110),(150,150),(95,200),(120,245),(180,245),(205,200),(150,150)]],
 9:[[(200,120),(150,150),(100,120),(110,65),(190,65),(205,120),(190,250)]]}
rng = np.random.RandomState(1)

def draw(dig, w, jit):
    im = Image.new("RGBA", (300, 300), (0, 0, 0, 255)); dr = ImageDraw.Draw(im)
    ang = rng.uniform(-.12, .12) * jit; sc = 1 + rng.uniform(-.15, .15) * jit
    for st in S[dig]:
        pts = []
        for x, y in st:
            x -= 150; y -= 150
            x, y = (x*math.cos(ang)-y*math.sin(ang))*sc, (x*math.sin(ang)+y*math.cos(ang))*sc
            pts.append((150+x+rng.normal(0, 3)*jit, 150+y+rng.normal(0, 3)*jit))
        dr.line(pts, fill=(255, 255, 255, 255), width=w, joint="curve")
        for x, y in pts: dr.ellipse([x-w/2, y-w/2, x+w/2, y+w/2], fill=(255, 255, 255, 255))
    return np.asarray(im)

if __name__ == "__main__":
    model, scaler = load_artifacts()
    res = {}
    for w in (14, 18, 22):
        ok = tot = 0; per = {k: 0 for k in range(10)}
        for k in range(10):
            for r in range(15):
                f = canvas_to_features(draw(k, w, 0 if r == 0 else 1))
                p, _ = predict_digit(model, scaler, f); ok += p == k; per[k] += p == k; tot += 1
        res[f"pen_width_{w}"] = {"correct": int(ok), "total": tot, "accuracy": round(ok/tot, 4),
                                 "per_digit_correct_of_15": per}
        print(w, ok, "/", tot)
    os.makedirs("outputs", exist_ok=True)
    json.dump(res, open("outputs/ui_stroke_sanity_test.json", "w"), indent=2)
