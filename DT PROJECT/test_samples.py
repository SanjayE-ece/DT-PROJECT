import cv2, os
from hud.detector import TrafficSignDetector
from hud.inference_engine import TrafficSignInferenceEngine

detector = TrafficSignDetector()
engine = TrafficSignInferenceEngine()

samples_dir = r"c:\DT PROJECT\assets\samples"
for f in sorted(os.listdir(samples_dir)):
    if f.endswith('.png'):
        path = os.path.join(samples_dir, f)
        img = cv2.imread(path)
        rois = detector.extract_rois(img)
        pred_direct = engine.predict_roi(img)
        print(f"=== {f} ===")
        if pred_direct:
            print(f"  Direct predict: {pred_direct['class_id']} ({pred_direct['confidence']*100:.1f}%)")
        else:
            print(f"  Direct predict: None")

        print(f"  ROIs extracted: {len(rois)}")
        for i, r in enumerate(rois):
            pred = engine.predict_roi(r['roi'], r['shape_hint'])
            p_class = pred['class_id'] if pred else 'NONE'
            p_conf = f"{pred['confidence']*100:.1f}%" if pred else '0%'
            print(f"    ROI #{i+1} {r['bbox']} hint={r['shape_hint']}: {p_class} ({p_conf})")
