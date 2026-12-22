"""Prepare a local, click-to-label needle and gripper keypoint set from SutureBot2."""
import argparse
import csv
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

VIEW = "observation.images.endoscope.left"
PICKUP = re.compile(r"\b(needle\b.{0,45}\b(pickup|pick\s*up|grab|grasp)\b|"
                    r"(pickup|pick\s*up|grab|grasp)\b.{0,65}\bneedle\b)", re.I)
EXCLUDE = re.compile(r"\b(suture end|thread|tissue|throw|regrasp|handover|hand over)\b", re.I)
POINTS = ("left_tip", "left_base", "right_tip", "right_base", "needle_tip", "needle_axis")


def choose_clips(catalog, data, limits):
    batches = {}
    clips = {"train": [], "dev": []}
    for ep in catalog["episodes"]:
        split = ep["split"]
        if split not in clips:
            continue
        batch = ep["batch"]
        if batch not in batches:
            root = data / batch / "dvrk_wound_closure"
            info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
            by_id = {}
            with (root / "labels.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        label = json.loads(line)
                        if all(k in label for k in ("start_frame", "end_frame", "label")):
                            by_id.setdefault(label["episode_index"], []).append(label)
            batches[batch] = (root, info, by_id)
        root, info, by_id = batches[batch]
        index = ep["episode_index"]
        for row in sorted(by_id.get(index, []), key=lambda item: item["start_frame"]):
            label = row["label"]
            lo, hi = int(row["start_frame"]), min(int(row["end_frame"]), ep["frames"])
            if lo < 0 or hi - lo < 12 or not PICKUP.search(label) or EXCLUDE.search(label):
                continue
            video = root / info["video_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index, video_key=VIEW)
            clips[split].append((ep["key"], lo, hi, video, label))
            break
    rng = random.Random(0)
    for split, candidates in clips.items():
        if not candidates:
            raise ValueError(f"No needle-pickup candidate in {split}.")
        candidates.sort()
        rng.shuffle(candidates)
        yield split, candidates[:limits[split]]


def extract(clip, split, step, out, ffmpeg):
    episode, lo, hi, video, label = clip
    frames = list(range(lo, hi, step))
    if not video.is_file():
        raise FileNotFoundError(video)
    folder = out / "images" / episode
    folder.mkdir(parents=True)
    select = f"select=between(n\\,{lo}\\,{hi-1})*not(mod(n-{lo}\\,{step}))"
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(video),
                    "-map", "0:v:0", "-vf", select, "-frames:v", str(len(frames)),
                    "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0",
                    str(folder / "%05d.jpg")], check=True)
    if len(list(folder.glob("*.jpg"))) != len(frames):
        raise ValueError(f"Unexpected extracted frame count: {episode}")
    print(f"{split} {episode}: {len(frames)} frames, [{lo}, {hi})", flush=True)
    return [dict(split=split, episode=episode, frame=frame, label=label,
                 image=f"images/{episode}/{i:05}.jpg") for i, frame in enumerate(frames)]


HTML = r"""<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SutureBot2 关键点标注</title>
<style>
body{font:16px system-ui,sans-serif;background:#131920;color:#edf2f7;margin:22px}
button,select,input{font:inherit;margin:4px;padding:7px;background:#263341;color:#fff;border:1px solid #627386;border-radius:4px}
canvas{max-width:100%;height:auto;display:block;cursor:crosshair;border:1px solid #546675}
#state{color:#7ee5bd} #note{color:#b9c7d6} label{margin-right:6px}
</style>
<h1>取针关键点标注</h1>
<p id="note">左、右按机器人臂身份区分。夹爪尖端取两爪尖端的中点，基点取靠近夹爪铰链的固定可见点。针方向从针尖指向其附近可见的针身点。看不清或身份无法确认时标为不可见。</p>
<p id="info"></p>
<label>点位 <select id="point"></select></label>
<button id="hidden">当前点不可见</button>
<button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="save">导出 CSV</button>
<label>导入已有 CSV <input id="load" type="file" accept=".csv"></label>
<p id="state"></p>
<canvas id="canvas"></canvas>
<script>
const frames = __FRAMES__, points = __POINTS__, key = 'suturebot2-pickup:' + location.pathname;
const names = ['左臂夹爪尖端','左臂夹爪基点','右臂夹爪尖端','右臂夹爪基点','针尖','针尖附近的针身点'];
const colors = ['#00e5a0','#00e5a0','#ffaf4d','#ffaf4d','#8fcaff','#8fcaff'];
const elem = id => document.getElementById(id);
const canvas = elem('canvas'), ctx = canvas.getContext('2d'), image = new Image();
const point = elem('point');
names.forEach((name,i) => point.add(new Option(name,i)));
let index = 0, data = {}, ready = false;
try { data = JSON.parse(localStorage.getItem(key) || '{}'); } catch {}
const id = row => row.episode + ':' + row.frame;
const current = () => data[id(frames[index])] ??= {};
function paint(){
  if (!ready) return;
  ctx.drawImage(image,0,0);
  const row = current();
  points.forEach((p,i) => {
    const v = row[p];
    if (!v || v.length !== 2) return;
    ctx.strokeStyle=colors[i]; ctx.lineWidth=3; ctx.beginPath();ctx.arc(v[0],v[1],5,0,7);ctx.stroke();
  });
  const marked = points.filter(p => Object.hasOwn(row,p)).length;
  elem('state').textContent = '已处理 ' + marked + ' / ' + points.length + ' 个点 · ' + names[point.selectedIndex];
}
function show(){
  ready = false;
  const row = frames[index], first = points.findIndex(p => !Object.hasOwn(current(),p));
  point.selectedIndex = Math.max(first,0);
  elem('info').textContent = (index+1)+' / '+frames.length+' · '+row.split+' · '+row.episode+' · 原帧 '+row.frame+' · '+row.label;
  image.src = row.image;
}
image.onload = () => { canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;ready=true;paint(); };
function mark(value){
  if(!ready) return;
  current()[points[point.selectedIndex]] = value;
  try { localStorage.setItem(key,JSON.stringify(data)); } catch {}
  const first=points.findIndex(p => !Object.hasOwn(current(),p));
  if(first >= 0) point.selectedIndex=first;
  paint();
}
canvas.onclick = e => {
  const b=canvas.getBoundingClientRect();
  mark([Math.min(canvas.width-1,Math.max(0,Math.floor((e.clientX-b.left)*canvas.width/b.width))),Math.min(canvas.height-1,Math.max(0,Math.floor((e.clientY-b.top)*canvas.height/b.height)))]);
};
elem('hidden').onclick=()=>mark([]);
point.onchange=paint;
function move(n){ index=Math.max(0,Math.min(frames.length-1,index+n));show(); }
elem('prev').onclick=()=>move(-1); elem('next').onclick=()=>move(1);
const header=['episode','split','frame','view',...points.flatMap(p=>[p+'_x',p+'_y',p+'_visible'])];
elem('save').onclick=()=>{
  const rows=[header.join(',')];
  frames.forEach(r=>{
    const row=data[id(r)];if(!row || !Object.keys(row).length) return;
    const vals=points.flatMap(p=>!Object.hasOwn(row,p)?['','','']:row[p].length?[...row[p],1]:['','',0]);
    rows.push([r.episode,r.split,r.frame,'endoscope.left',...vals].join(','));
  });
  const url=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
  const a=document.createElement('a'); a.href=url;a.download='geometry_labels.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
elem('load').onchange=async e=>{
  const lines=(await e.target.files[0].text()).trim().split(/\r?\n/);
  if(lines.shift()!==header.join(',')){alert('CSV 表头不匹配');return;}
  lines.forEach(l=>{
    const values=l.split(','), r=data[values[0]+':'+values[2]]??={};
    points.forEach((p,i)=>{
      const [x,y,v]=values.slice(4+3*i,7+3*i);
      if(v==='1')r[p]=[Number(x),Number(y)];
      if(v==='0')r[p]=[];
    });
  });show();
};
show();
</script>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("prepared_expanded/episodes.json"))
    parser.add_argument("--data", type=Path, default=Path("../../data"))
    parser.add_argument("--out", type=Path, default=Path("geometry_labelpack"))
    parser.add_argument("--train-clips", type=int, default=8)
    parser.add_argument("--dev-clips", type=int, default=4)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    if min(args.train_clips, args.dev_clips, args.step) < 1:
        parser.error("Clip counts and frame step must be positive.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg was not found. Run in outline1-sb2.")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Open its label.html or choose a new --out.")
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    groups = list(choose_clips(catalog, args.data, {"train": args.train_clips, "dev": args.dev_clips}))
    frames = []
    for split, clips in groups:
        for clip in clips:
            frames.extend(extract(clip, split, args.step, args.out, ffmpeg))
    payload = json.dumps(frames, ensure_ascii=False).replace("<", "\\u003c")
    page = HTML.replace("__FRAMES__", payload).replace("__POINTS__", json.dumps(POINTS))
    (args.out / "label.html").write_text(page, encoding="utf-8")
    with (args.out / "clips.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("split", "episode", "start_frame", "end_frame_exclusive", "source_label"))
        for split, clips in groups:
            writer.writerows((split, episode, lo, hi, label) for episode, lo, hi, _, label in clips)
    print(f"Open {args.out / 'label.html'} ({len(frames)} frames) in your browser.")


if __name__ == "__main__":
    main()
