"""
Phase 11 W2 - public weights, inference only (S-infer). Weights are downloaded at run time (Hugging Face / torch.hub) and not redistributed.
  owlvit omdetturbo : open-vocabulary detection of car / person on 200 KITTI Object images (seeded choice from the training split).
       value = mean AP50 (11-point) of Car+Van and Pedestrian+Person_sitting; DontCare, Truck, Tram, Misc, Cyclist and heavily occluded / < 25 px boxes are
       ignored. pass >= 0.10 (random boxes give about 0)
  cosplace eigenplaces : place recognition by global descriptor. Database = 1,000 KITTI Object images, queries = 300 of them after a synthetic change
       (random homography, crop, gain, blur, noise). value = recall@1; pass >= recall@1 of a 32x32 grey-pixel descriptor + 0.05
  eloftr : EfficientLoFTR matching on the homography test of p11_feat.py. value = MMA@3px of its matches; pass >= ORB on the same images
Every model runs a second time on 10 inputs; the outputs must repeat.
"""
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import p2common as P

K = P.DATA / "Physical_AI" / "KITTI_Object" / "training"
HF = {"owlvit": "google/owlvit-base-patch32", "omdetturbo": "omlab/omdet-turbo-swin-tiny-hf", "eloftr": "zju-community/efficientloftr"}
dev = "cuda" if torch.cuda.is_available() else "cpu"


def iou(a, b):
    l, r = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:]); w = np.clip(r - l, 0, None).prod(2); A = lambda x: (x[:, 2:] - x[:, :2]).prod(1); return w / (A(a)[:, None] + A(b)[None] - w + 1e-9), w / (A(a)[:, None] + 1e-9)


def ap50(det, gt, ig):                          # det: list of (image, score, box); gt / ig: image -> boxes
    det = sorted(det, key=lambda d: -d[1]); n = sum(len(v) for v in gt.values()); used = {k: np.zeros(len(v), bool) for k, v in gt.items()}; tp = []
    for i, _, b in det:
        b = b[None]; g = gt[i]; o = iou(b, g)[0][0] if len(g) else np.zeros(0); o = np.where(used[i], 0, o) if len(g) else o
        if len(o) and o.max() >= .5:
            used[i][o.argmax()] = True; tp.append(1)
        elif len(ig[i]) and (iou(b, ig[i])[1][0].max() > .5):
            continue
        else:
            tp.append(0)
    tp = np.array(tp); 
    if n == 0 or len(tp) == 0:
        return 0.
    c = np.cumsum(tp); rc, pr = c / n, c / np.arange(1, len(tp) + 1); return float(np.mean([pr[rc >= t].max() if (rc >= t).any() else 0 for t in np.linspace(0, 1, 11)]))


def unmeta(m):                                  # timm buffers that are not in the checkpoint can stay on the meta device: rebuild and copy them
    if any(b.is_meta for b in m.buffers()):
        import copy
        c = copy.deepcopy(m.config)
        for o in (c, getattr(c, "backbone_config", None)):
            if o is not None and hasattr(o, "use_pretrained_backbone"):
                o.use_pretrained_backbone = False
        src = dict(type(m)(c).named_buffers())
        for n, b in list(m.named_buffers()):
            if b.is_meta:
                p, _, k = n.rpartition("."); m.get_submodule(p)._buffers[k] = src[n].clone()
    assert not any(p.is_meta for p in m.parameters()), "parameters without data"; return m


def ovd(kind, job):
    import transformers as T
    from PIL import Image
    pc = T.AutoProcessor.from_pretrained(HF[kind]); m = (T.OwlViTForObjectDetection if kind == "owlvit" else T.OmDetTurboForObjectDetection).from_pretrained(HF[kind]); m = unmeta(m).to(dev).eval(); ids = sorted(p.stem for p in (K / "image_2").glob("*.png")); ids = sorted(np.random.RandomState(777).choice(ids, min(200, len(ids)), False)); job.extra(transformers=T.__version__, weights=HF[kind], params_m=sum(p.numel() for p in m.parameters()) / 1e6)

    def run(i):
        im = Image.open(K / "image_2" / f"{i}.png").convert("RGB"); sz = [(im.height, im.width)]
        with torch.no_grad():
            if kind == "owlvit":
                x = pc(text=[["a photo of a car", "a photo of a person"]], images=im, return_tensors="pt").to(dev); o = m(**x); s, l = o.logits[0].sigmoid().max(-1); c = o.pred_boxes[0]; b = torch.cat([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1)
                h, w = sz[0]; b = b * max(h, w) if o.pred_boxes.shape[1] == 0 else b * torch.tensor([w, h, w, h], device=b.device); k = s > .02
                from torchvision.ops import batched_nms
                b, s, l = b[k], s[k], l[k]; q = batched_nms(b, s, l, .5); return b[q].cpu().numpy(), s[q].cpu().numpy(), l[q].cpu().numpy()
            x = pc(im, text=[["car", "person"]], return_tensors="pt").to(dev); o = m(**x)
            try:
                r = pc.post_process_grounded_object_detection(o, text_labels=[["car", "person"]], target_sizes=sz, threshold=.05, nms_threshold=.5)[0]
            except TypeError:
                r = pc.post_process_grounded_object_detection(o, classes=[["car", "person"]], target_sizes=sz, score_threshold=.05, nms_threshold=.5)[0]
            nm = r.get("text_labels", r.get("classes", r.get("labels"))); return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), np.array([{"car": 0, "person": 1}.get(c, c) if isinstance(c, str) else int(c) for c in nm])
    D, G, I = {0: [], 1: []}, {0: {}, 1: {}}, {0: {}, 1: {}}; own = [{"Car", "Van"}, {"Pedestrian", "Person_sitting"}]
    for i in ids:
        b, s, l = run(i); q = [r.split() for r in open(K / "label_2" / f"{i}.txt")]
        for c in (0, 1):
            D[c] += [(i, float(s[j]), b[j].astype(float)) for j in range(len(b)) if l[j] == c]; bx = [(np.array(r[4:8], float), r[0] in own[c] and int(r[2]) < 2 and float(r[7]) - float(r[5]) >= 25) for r in q]; G[c][i] = np.array([x for x, k in bx if k]).reshape(-1, 4); I[c][i] = np.array([x for x, k in bx if not k]).reshape(-1, 4)
    a = [ap50(D[c], G[c], I[c]) for c in (0, 1)]; rep = max((float(np.abs(run(i)[1] - run(i)[1]).max()) if len(run(i)[1]) else 0.) for i in ids[:10]); job.extra(ap50_car=a[0], ap50_person=a[1], images=len(ids), gt_car=sum(map(len, G[0].values())), gt_person=sum(map(len, G[1].values())), repeat_diff=rep, data="KITTI Object")
    return float(np.mean(a)), .1, rep


def place(kind, job):
    if kind == "cosplace":
        m = torch.hub.load("gmberton/cosplace", "get_trained_model", backbone="ResNet18", fc_output_dim=512, trust_repo=True)
    else:
        m = torch.hub.load("gmberton/eigenplaces", "get_trained_model", backbone="ResNet18", fc_output_dim=512, trust_repo=True)
    m = m.to(dev).eval(); rng = np.random.RandomState(777); ids = sorted((K / "image_2").glob("*.png")); ids = [ids[i] for i in rng.choice(len(ids), min(1000, len(ids)), False)]; qi = rng.choice(len(ids), min(300, len(ids)), False); mean, std = np.array([.485, .456, .406]), np.array([.229, .224, .225])

    def change(x):
        h, w = x.shape[:2]; c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); d = np.float32(c + rng.uniform(0, .12, (4, 2)) * [w, h] * np.sign([[1, 1], [-1, 1], [-1, -1], [1, -1]])); y = cv2.warpPerspective(x, cv2.getPerspectiveTransform(d, c), (w, h)).astype(np.float32); return np.clip(cv2.GaussianBlur(y, (0, 0), 1.2) * rng.uniform(.5, 1.4) + rng.normal(0, 10, y.shape), 0, 255).astype(np.uint8)

    def dsc(ims):
        o, p = [], []
        for x in ims:
            t = torch.from_numpy(((cv2.resize(x, (640, 224))[..., ::-1] / 255. - mean) / std).astype(np.float32)).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                o.append(F.normalize(m(t).float(), dim=1).cpu())
            g = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel(); p.append(torch.from_numpy((g - g.mean()) / (np.linalg.norm(g - g.mean()) + 1e-6)))
        return torch.cat(o), torch.stack(p)
    db = dsc(cv2.imread(str(f)) for f in ids); qs = dsc(change(cv2.imread(str(ids[i]))) for i in qi); y = torch.from_numpy(qi); r1 = [float(((q @ d.T).argmax(1) == y).float().mean()) for q, d in zip(qs, db)]; rep = float((dsc([cv2.imread(str(f)) for f in ids[:10]])[0] - db[0][:10]).abs().max())
    job.extra(weights=f"gmberton/{kind} ResNet18 512", pixel_recall1=r1[1], recall5=float(((qs[0] @ db[0].T).topk(5, 1)[1] == y[:, None]).any(1).float().mean()), database=len(ids), queries=len(qi), repeat_diff=rep, data="KITTI Object, synthetic query change"); return r1[0], r1[1] + .05, rep


def fine_matching(self, f0, f1, kp, scale):
    """Replaces EfficientLoFTRForKeypointMatching._fine_matching. The library (4.57, 5.27) added a batch axis but kept the axis numbers of the authors'
    code: the softmax runs over the key points instead of the window and the offset is always that of window cell 0, so points stay on the 8-pixel
    grid. Here the axes follow the authors' formulas (dual softmax over both windows, arg-max offset, 3x3 expectation)."""
    B, N, WW, D = f0.shape; W = int(round(WW ** .5)); d = self.config.fine_matching_slice_dim; a0, b0 = f0.split(D - d, -1); a1, b1 = f1.split(D - d, -1); c = a0 @ a1.transpose(-1, -2) / a0.shape[-1]; c = c.softmax(2) * c.softmax(3); c = c.view(B, N, WW, W + 2, W + 2)[..., 1:-1, 1:-1].reshape(B, N, -1); i = c.argmax(-1); l, r = i // WW, i % WW
    off = lambda j: torch.stack([j % W, j // W], -1).to(f0.dtype) - W // 2 + .5; k0, k1 = kp[:, 0] + off(l) * scale, kp[:, 1] + off(r) * scale
    e = (b0 @ b1.transpose(-1, -2) / d ** .5).view(B, N, WW, W + 2, W + 2); t = torch.arange(-1, 2, device=f0.device); b, n = torch.arange(B, device=f0.device)[:, None, None, None], torch.arange(N, device=f0.device)[None, :, None, None]
    h = e[b, n, l[..., None, None], (r // W)[..., None, None] + t[None, None, :, None], (r % W)[..., None, None] + t[None, None, None, :]].flatten(2).div(self.config.fine_matching_regress_temperature).softmax(-1).view(B, N, 3, 3); u = torch.stack([(h.sum(2) * t).sum(-1), (h.sum(3) * t).sum(-1)], -1)
    return torch.stack([k0, k1 + u * scale], 1)


def eloftr(job):
    import transformers as T
    from PIL import Image
    import p11_feat as E
    C = T.EfficientLoFTRForKeypointMatching; org = C._get_matches_from_scores

    def aligned(self, scores):                  # the library returns image-0 points indexed by image-1 cells and image-1 points indexed by image-0 cells,
        i, sc = org(self, scores); to1, s1 = i[:, 1], sc[:, 1]; me = torch.arange(to1.shape[1], device=to1.device)[None].expand_as(to1)   # so slot n of the two lists is not one match;
        return torch.stack([torch.where(to1 > -1, me, -1), to1], 1), torch.stack([s1, s1], 1)                                       # here slot n = (cell n of image 0, its match in image 1)
    C._get_matches_from_scores = aligned; C._fine_matching = fine_matching; job.extra(aligned_matches=True, fine_stage_axes_corrected=True)
    pc = T.AutoImageProcessor.from_pretrained(HF["eloftr"]); m = C.from_pretrained(HF["eloftr"]).to(dev).eval(); files = sorted(E.SEQ.glob("*.png")); job.extra(transformers=T.__version__, weights=HF["eloftr"])

    def run(A, B_):
        im = [Image.fromarray(x[..., ::-1]) for x in (A, B_)]; x = pc([im], return_tensors="pt").to(dev)
        with torch.no_grad():
            r = pc.post_process_keypoint_matching(m(**x), [[(A.shape[0], A.shape[1])] * 2], threshold=.2)[0]
        return r["keypoints0"].float().cpu().numpy(), r["keypoints1"].float().cpu().numpy()
    rng = np.random.RandomState(P.SEED); v, n, rep = [], [], 0.
    for j, i in enumerate(np.linspace(0, len(files) - 4, 20).astype(int)):
        A = cv2.imread(str(files[i])); W_, H = E.warp(A, rng); a, b = run(A, W_); n.append(len(a)); v.append(float((np.linalg.norm(cv2.perspectiveTransform(a[None].astype(np.float32), H)[0] - b, axis=1) < 3).mean()) if len(a) >= 20 else 0.)
        if j < 3:
            c, _ = run(A, W_); rep = max(rep, float(abs(len(c) - len(a))))
    o = E.evaluate(*E.classic("orb"), files, P.SEED)["mma3"]; job.extra(matches=float(np.mean(n)), orb_mma3=o, repeat_diff=rep, data="KITTI tracking 0005"); return float(np.mean(v)), o, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--name", required=True); a = ap.parse_args(); grp = {"owlvit": "OVD", "omdetturbo": "OVD", "eloftr": "FEAT"}.get(a.model, "PLACE")

    def body(job):
        try:
            v, mn, rep = ovd(a.model, job) if grp == "OVD" else eloftr(job) if grp == "FEAT" else place(a.model, job)
        except (OSError, ImportError, AttributeError) as e:
            import traceback; traceback.print_exc(); job.extra(error=f"{type(e).__name__}: {str(e)[:300]}"); job.finish(None, "blocked", "download_or_load"); return
        job.res["criteria"]["metric_min"] = round(mn, 4); job.extra(seed=P.SEED); job.finish(v, *(("ok", "") if rep < 1e-2 else ("fail", "not_repeatable")))
    P.run_guarded(lambda: P.Job(a.name, grp, "S-infer", {"OVD": "mAP50_car_person", "FEAT": "MMA_3px", "PLACE": "recall_at_1"}[grp], criteria={"metric_min": 0.}), body)
