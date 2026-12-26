"""Render the interval chart using only the standard library."""
from pathlib import Path
import csv


def draw(out):
    with (out / "policies.csv").open() as f:
        rows = list(csv.DictReader(f))[1:4]
    x = lambda v: 646+float(v)*5.45
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="340" viewBox="0 0 940 340">',
             '<rect width="940" height="340" rx="14" fill="#102439"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#f3f7fc">',
             '<text x="28" y="42" font-size="23" font-weight="bold">Can the extra purchases cover the promotion?</text>',
             '<text x="28" y="73" font-size="15">Incremental revenue after contact cost · USD per 1,000 eligible customers · 95% intervals</text>']
    for v in range(-80,31,20):
        parts.append(f'<path d="M{x(v)} 100v180" stroke="#a4bfd4" opacity="{.9 if v==0 else .23}"/>'
                     f'<text x="{x(v)}" y="303" text-anchor="middle" font-size="14">{v}</text>')
    for i,r in enumerate(rows):
        label = ["Send to all","Response · 25%","Uplift · 25%"][i]
        y = 128+i*60
        a,b,m = [x(r[k]) for k in ("low","high","net_per_1000")]
        c = "#ff927f" if i==0 else "#52dfc4"
        val = float(r["net_per_1000"])
        parts.append(f'<text x="28" y="{y+6}" font-size="17">{label}</text>'
                     f'<path d="M{a} {y}H{b} M{a} {y-8}v16 M{b} {y-8}v16" stroke="{c}" stroke-width="3"/>'
                     f'<circle cx="{m}" cy="{y}" r="7" fill="{c}"/>'
                     f'<text x="900" y="{y+6}" text-anchor="end" font-size="18" fill="{c}">{val:+.2f}</text>')
    (out / "decision.svg").write_text("\n".join(parts+["</g></svg>"]), encoding="utf-8")
