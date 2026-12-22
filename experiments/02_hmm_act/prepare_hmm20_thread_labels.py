"""Prepare a local click-label pack for SutureBot2 thread targets."""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

from hmm20_original import HERE, read_json, read_jsonl

VIEW = "observation.images.endoscope.left"
LOOP = re.compile(r"\b(through|into|inside|across|pass|feed|guide)\b.{0,90}\b(loop|ring|opening)\b|\b(loop|ring)\b.{0,70}\b(through|pass|feed)\b", re.I)
TAIL = re.compile(r"\b(tail|short end|long end|free end|suture end|thread end|end of the (thread|suture))\b", re.I)
THREAD = re.compile(r"\b(pull|tension|tighten|draw|traction|retract)\b.{0,80}\b(thread|suture|knot)\b|\b(thread|suture)\b.{0,60}\b(taut|tight|through)\b", re.I)
NEEDLE_ONLY = re.compile(r"\b(pull|draw)\b.{0,22}\b(?:the )?needle\b", re.I)
CATEGORIES = ("thread", "tail", "loop")


def category(label):
    if LOOP.search(label):
        return "loop"
    if TAIL.search(label):
        return "tail"
    if THREAD.search(label) and not NEEDLE_ONLY.search(label):
        return "thread"
    return None


def choose_segments(catalog, data, max_train, max_dev):
    by_batch = defaultdict(dict)
    for ep in catalog["episodes"]:
        if ep["split"] in ("train", "dev"):
            by_batch[ep["batch"]][ep["episode_index"]] = ep

    candidates = defaultdict(lambda: defaultdict(list))
    videos = {}
    for batch, by_index in by_batch.items():
        root = data / batch / "dvrk_wound_closure"
        info = read_json(root / "meta/info.json")
        for row in read_jsonl(root / "labels.jsonl"):
            ep = by_index.get(row.get("episode_index"))
            label = row.get("label")
            if not ep or not isinstance(label, str) or "start_frame" not in row or "end_frame" not in row:
                continue
            kind = category(label)
            if not kind:
                continue
            start = max(0, int(row["start_frame"]))
            end = min(ep["frames"], int(row["end_frame"]))
            if end - start < 3:
                continue
            key, index = ep["key"], ep["episode_index"]
            path = root / info["video_path"].format(video_key=VIEW, episode_index=index,
                                                     episode_chunk=index // info["chunks_size"])
            if not path.is_file():
                raise FileNotFoundError(path)
            videos[key] = path
            candidates[ep["split"], kind][key].append((start, end, label))

    selected = defaultdict(dict)
    for split, limit in (("train", max_train), ("dev", max_dev)):
        for kind in CATEGORIES:
            per_episode = candidates[split, kind]
            # Spread the reading workload across distinct demonstrations before adding any second clip.
            pool = sorted(per_episode, key=lambda key: (-max(b-a for a, b, _ in per_episode[key]), key))
            print(f"{split} {kind}: {len(pool)} candidate episodes; taking up to {limit}", flush=True)
            for key in pool[:limit]:
                start, end, label = max(per_episode[key], key=lambda item: (item[1] - item[0], -item[0]))
                for f in dict.fromkeys(start + round((end - start - 1) * p) for p in (.25, .55, .80)):
                    selected[key].setdefault(f, dict(episode=key, split=split, frame=f,
                                                       hint=kind, label=label))
    if not selected:
        raise ValueError("No matching train/dev action labels in prepared episodes.")
    return selected, videos


def export_images(selected, videos, out):
    manifest = []
    for key, subset in sorted(selected.items()):
        target = out / "images" / key
        target.mkdir(parents=True, exist_ok=True)
        frames = sorted(subset)
        filt = "select=" + "+".join(rf"eq(n\,{frame})" for frame in frames)
        command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", "2",
                   "-i", str(videos[key]), "-map", "0:v:0", "-an", "-vf", filt,
                   "-frames:v", str(len(frames)), "-fps_mode", "passthrough",
                   "-q:v", "2", "-start_number", "0"]
        with TemporaryDirectory(dir=target) as temp:
            staging = Path(temp)
            subprocess.run([*command, str(staging / "%04d.jpg")], check=True)
            if len(list(staging.glob("*.jpg"))) != len(frames):
                raise RuntimeError(f"Unexpected decoded frame count for {key}.")
            for index, frame in enumerate(frames):
                filename = f"{index:04}.jpg"
                (staging / filename).replace(target / filename)
                manifest.append(dict(**subset[frame], image=f"images/{key}/{filename}"))
        print(f"Exported {key}: {len(frames)} frames", flush=True)
    return sorted(manifest, key=lambda item: (item["split"] != "train", item["episode"], item["frame"]))


PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>HMM20 缝线目标标注</title>
<style>
body{font:16px system-ui;background:#17212d;color:#eef3f8;margin:20px}
button,select{font:inherit;margin:4px;padding:7px;background:#273a4d;color:white;border:1px solid #7d92a7}
canvas{display:block;max-width:100%;height:auto;cursor:crosshair;margin-top:10px}
#state{color:#b6e5bb} #help{max-width:1000px} 
</style>
<h1>HMM20 缝线目标标注</h1>
<p id="help">逐帧查看左右臂实际在操作的目标。先选臂和类别，再点目标。若方向可辨，切到「方向点」沿同一段线再点一个近点。看不清时保留缺失。画面里的动作文字仅用于找到候选帧。</p>
<p id="info"></p>
<button id="prev">上一帧</button><button id="next">下一帧</button>
<label>机械臂 <select id="arm"><option value="left">左臂</option><option value="right">右臂</option></select></label>
<label>目标 <select id="kind"><option value="">请选择</option><option value="thread">接触／牵拉的线段</option><option value="tail">线尾抓持处</option><option value="loop">穿过的环口</option><option value="inactive">该臂无当前目标</option><option value="uncertain">无法判断</option><option value="other">其它目标</option></select></label>
<label>点位 <select id="point"><option value="target">目标点</option><option value="axis">方向点</option></select></label>
<button id="hidden">当前点不可见</button><button id="clear">清除此臂</button>
<button id="save">导出 CSV</button>
<p id="state"></p>
<canvas id="canvas"></canvas>
<script>
const rows = __ROWS__;
const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const storage = 'hmm20-thread-v1:' + location.pathname;
let annotations = {};
try { annotations = JSON.parse(localStorage.getItem(storage) || '{}'); } catch {}
let cursor=0, image=null;
const key = (r,arm) => r.episode + '|' + r.frame + '|' + arm;
const current = () => annotations[key(rows[cursor],$('arm').value)] ??= {};
const persist = () => { try { localStorage.setItem(storage,JSON.stringify(annotations)); } catch {} };
const marked = p => Array.isArray(p) ? '已点' : p === null ? '不可见' : '空';
function paint() {
  if (!image) return;
  ctx.drawImage(image,0,0);
  const r=rows[cursor], active=$('arm').value;
  for (const [arm,color] of [['left','#5EE89D'],['right','#FFAE72']]) {
    const a=annotations[key(r,arm)] || {};
    for (const part of ['target','axis']) {
      if (!Array.isArray(a[part])) continue;
      ctx.lineWidth=arm===active ? 4 : 2;
      ctx.strokeStyle=color;
      ctx.beginPath();
      ctx.arc(...a[part],part==='target'?8:5,0,2*Math.PI);
      ctx.stroke();
    }
    if (Array.isArray(a.target) && Array.isArray(a.axis)) {
      ctx.beginPath();ctx.moveTo(...a.target);ctx.lineTo(...a.axis);ctx.stroke();
    }
  }
  const a=current();
  $('kind').value=a.kind || '';
  const done=Object.values(annotations).filter(a=>a.kind &&
    (!['thread','tail','loop'].includes(a.kind) || a.target!==undefined)).length;
  $('state').textContent='当前臂目标 '+marked(a.target)+' · 方向 '+marked(a.axis)+' · 已记录 '+done+' / '+(rows.length*2)+' 个臂帧';
}
function show() {
  const r=rows[cursor];
  $('info').textContent=(cursor+1)+' / '+rows.length+' · '+r.split+' · '+r.episode+' · 原始帧 '+r.frame+' · '+r.label;
  $('point').value='target';
  image=null;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const img=new Image();
  img.onload=()=>{
    if (rows[cursor]!==r) return;
    canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;image=img;paint();
  };
  img.src=r.image;
}
function step(delta) { cursor=Math.max(0,Math.min(rows.length-1,cursor+delta));show(); }
function mark(point) {
  if (!image) return;
  const a=current();
  if (!['thread','tail','loop'].includes(a.kind)) { alert('请先选择可标注的目标类别。');return; }
  const part=$('point').value;
  if (part==='axis' && !Array.isArray(a.target)) { alert('请先点出目标位置。');return; }
  a[part]=point;
  if (part==='target' && point===null) delete a.axis;
  if (part==='target' && Array.isArray(point)) $('point').value='axis';
  a.width=canvas.width;a.height=canvas.height;
  persist();paint();
}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('arm').onchange=()=>{$('point').value='target';paint();};
$('kind').onchange=()=>{
  const a=current(), kind=$('kind').value;
  if (kind!==a.kind) { delete a.target;delete a.axis; }
  a.kind=kind; $('point').value='target'; persist();paint();
};
$('hidden').onclick=()=>mark(null);
$('clear').onclick=()=>{delete annotations[key(rows[cursor],$('arm').value)];$('point').value='target';persist();paint();};
canvas.onclick=e=>{
  const box=canvas.getBoundingClientRect();
  const pixel=(v,bound)=>Math.max(0,Math.min(bound-1,Math.floor(v)));
  mark([pixel((e.clientX-box.left)*canvas.width/box.width,canvas.width),
        pixel((e.clientY-box.top)*canvas.height/box.height,canvas.height)]);
};
function fields(p) { return Array.isArray(p) ? [...p,'visible'] : ['','',p===null?'hidden':'unmarked']; }
$('save').onclick=()=>{
  const lines=['episode,split,frame,arm,target_kind,target_x,target_y,target_status,axis_x,axis_y,axis_status,view_width,view_height'];
  for (const r of rows) for (const arm of ['left','right']) {
    const a=annotations[key(r,arm)];
    if (a?.kind) lines.push([r.episode,r.split,r.frame,arm,a.kind,...fields(a.target),...fields(a.axis),
                            a.width??'',a.height??''].join(','));
  }
  if (lines.length===1) {alert('当前没有可导出的标注。');return;}
  const url=URL.createObjectURL(new Blob([lines.join('\n')+'\n'],{type:'text/csv'}));
  const link=document.createElement('a');link.href=url;link.download='hmm20_thread_labels.csv';
  link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
document.addEventListener('keydown',e=>{
  if (document.activeElement.tagName==='SELECT') return;
  if (e.key==='ArrowLeft' || e.key==='ArrowRight') {
    e.preventDefault();step(e.key==='ArrowLeft'?-1:1);
  }
});
show();
</script></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    parser.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    parser.add_argument("--out", type=Path, default=HERE / "hmm20_thread_labelpack")
    parser.add_argument("--train-per-target", type=int, default=8)
    parser.add_argument("--dev-per-target", type=int, default=4)
    args = parser.parse_args()
    if min(args.train_per_target, args.dev_per_target) < 1:
        parser.error("Both episode limits must be positive.")
    if which("ffmpeg") is None:
        parser.error("ffmpeg is not on PATH.")
    selected, videos = choose_segments(read_json(args.prepared / "episodes.json"),
                                       args.data, args.train_per_target, args.dev_per_target)
    manifest = export_images(selected, videos, args.out)
    replacement = json.dumps(manifest, ensure_ascii=False).replace("<", r"\u003c")
    (args.out / "label.html").write_text(PAGE.replace("__ROWS__", replacement), encoding="utf-8")
    (args.out / "frames.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(manifest)} original frames. Open {args.out.resolve() / 'label.html'}", flush=True)


if __name__ == "__main__":
    main()
