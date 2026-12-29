"""A small drawing board that writes the same picture as an editable draw.io file and as SVG."""
from html import escape
import re

FONT = "Inter, Helvetica, Arial, sans-serif"


class Board:
    def __init__(self, w, h, background="#ffffff"):
        self.w, self.h, self.svg, self.xml, self.n = w, h, [], [], 1
        self.background = background

    def cell(self, style, value="", geo="", edge=False):
        self.n += 1
        kind = 'edge="1"' if edge else 'vertex="1"'
        self.xml.append(f'<mxCell id="c{self.n}" value="{escape(value, True)}" style="{escape(style, True)}" {kind} parent="1">{geo}</mxCell>')

    @staticmethod
    def box(x, y, w, h):
        return f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>'

    def rect(self, x, y, w, h, fill="none", line="none", width=1, r=0, dash=None, alpha=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{line}" stroke-width="{width}" fill-opacity="{alpha}"{d}/>')
        arc = f"rounded=1;absoluteArcSize=1;arcSize={2 * r};" if r else "rounded=0;"
        self.cell(f"{arc}html=1;fillColor={fill};strokeColor={line};strokeWidth={width};fillOpacity={100 * alpha:.0f};" + (f"dashed=1;dashPattern={dash.replace(',', ' ')};" if dash else ""), geo=self.box(x, y, w, h))

    def oval(self, x, y, rx, ry=None, fill="none", line="none", width=1, alpha=1):
        ry = ry or rx
        self.svg.append(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{line}" stroke-width="{width}" fill-opacity="{alpha}"/>')
        self.cell(f"ellipse;html=1;fillColor={fill};strokeColor={line};strokeWidth={width};fillOpacity={100 * alpha:.0f};", geo=self.box(x - rx, y - ry, 2 * rx, 2 * ry))

    def text(self, x, y, s, size=13, color="#1b2430", anchor="start", bold=False, w=None, italic=False, halo=False):
        """s may hold <b>, <i>, <sub> and line breaks (\\n). y is the middle of the first line."""
        lines = s.split("\n")
        step = size * 1.32
        style = f'font-family="{FONT}" font-size="{size}" fill="{color}" text-anchor="{anchor}"' + (' font-weight="650"' if bold else "") + (' font-style="italic"' if italic else "")
        if halo:
            style += ' stroke="#ffffff" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round"'
        for i, t in enumerate(lines):
            t = escape(t, False)
            for a, b, c in (("b", '<tspan font-weight="650">', "</tspan>"), ("i", '<tspan font-style="italic">', "</tspan>"),
                            ("sub", f'<tspan font-size="{0.72 * size:.1f}" dy="{0.25 * size:.1f}">', f'</tspan><tspan dy="{-0.25 * size:.1f}">\u200b</tspan>')):
                t = t.replace(f"&lt;{a}&gt;", b).replace(f"&lt;/{a}&gt;", c)
            self.svg.append(f'<text x="{x}" y="{y + i * step + 0.35 * size:.1f}" {style}>{t}</text>')
        plain = max(len(re.sub("<[^>]+>", "", t)) for t in lines)
        w = w or plain * size * 0.62 + 10
        x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
        al = {"start": "left", "middle": "center", "end": "right"}[anchor]
        v = "<br>".join(lines)
        if bold:
            v = f"<b>{v}</b>"
        if italic:
            v = f"<i>{v}</i>"
        self.cell(f"text;html=1;whiteSpace=nowrap;fontFamily=Inter,Helvetica;align={al};verticalAlign=middle;fontSize={size};fontColor={color};spacing=0;",
                  v, self.box(x0, y - step / 2, w, step * len(lines)))

    def line(self, pts, color="#1b2430", width=1.5, dash=None, arrow=False, alpha=1, start=False, curve=False):
        head = 3.2 * width + 4
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = [tuple(q) for q in pts]
        q = list(p)
        def back(a, b):
            l = max(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5, 1e-6)
            return (b[0] + (a[0] - b[0]) / l * head * 0.8, b[1] + (a[1] - b[1]) / l * head * 0.8), ((b[0] - a[0]) / l, (b[1] - a[1]) / l)
        def tip(b, u):
            nx, ny = -u[1], u[0]
            a1 = (b[0] - u[0] * head + nx * head * 0.42, b[1] - u[1] * head + ny * head * 0.42)
            a2 = (b[0] - u[0] * head - nx * head * 0.42, b[1] - u[1] * head - ny * head * 0.42)
            self.svg.append(f'<polygon points="{b[0]:.1f},{b[1]:.1f} {a1[0]:.1f},{a1[1]:.1f} {a2[0]:.1f},{a2[1]:.1f}" fill="{color}" fill-opacity="{alpha}"/>')
        if arrow:
            q[-1], u = back(p[-2], p[-1]); tip(p[-1], u)
        if start:
            q[0], u = back(p[1], p[0]); tip(p[0], u)
        self.svg.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in q)}" fill="none" stroke="{color}" stroke-width="{width}" stroke-opacity="{alpha}" stroke-linejoin="round" stroke-linecap="{"butt" if dash or arrow else "round"}"{d}/>')
        mid = "".join(f'<mxPoint x="{a:.1f}" y="{b:.1f}"/>' for a, b in p[1:-1])
        geo = (f'<mxGeometry relative="1" as="geometry"><mxPoint x="{p[0][0]:.1f}" y="{p[0][1]:.1f}" as="sourcePoint"/><mxPoint x="{p[-1][0]:.1f}" y="{p[-1][1]:.1f}" as="targetPoint"/>'
               + (f'<Array as="points">{mid}</Array>' if mid else "") + "</mxGeometry>")
        self.cell(f"endArrow={'block' if arrow else 'none'};startArrow={'block' if start else 'none'};endFill=1;startFill=1;endSize={head * 0.6:.0f};startSize={head * 0.6:.0f};html=1;rounded=0;strokeColor={color};strokeWidth={width};opacity={100 * alpha:.0f};"
                  + (f"dashed=1;dashPattern={dash.replace(',', ' ')};" if dash else ""), geo=geo, edge=True)

    def polygon(self, pts, fill="none", line="none", width=1, alpha=1):
        """A free shape. In draw.io it becomes one shape that can be moved, scaled and recoloured."""
        self.svg.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{fill}" stroke="{line}" stroke-width="{width}" stroke-linejoin="round" fill-opacity="{alpha}"/>')
        x0, y0, x1, y1 = min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)
        w, h = max(x1 - x0, .1), max(y1 - y0, .1)
        c = ",".join(f"[{(a - x0) / w:.4f},{(b - y0) / h:.4f}]" for a, b in pts)
        self.cell(f"shape=mxgraph.basic.polygon;polyCoords=[{c}];polyline=0;html=1;fillColor={fill};strokeColor={line};strokeWidth={width};fillOpacity={100 * alpha:.0f};", geo=self.box(x0, y0, w, h))

    def image(self, x, y, w, h, png_base64, smooth=False):
        r = "" if smooth else ' style="image-rendering:pixelated"'
        self.svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" href="data:image/png;base64,{png_base64}"{r}/>')
        self.cell(f"shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/png,{png_base64};", geo=self.box(x, y, w, h))

    def save(self, stem, name="System model"):
        s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}"><rect width="100%" height="100%" fill="{self.background}"/>' + "\n".join(self.svg) + "</svg>"
        open(stem + ".svg", "w").write(s)
        open(stem + ".drawio", "w").write(f'<mxfile host="app.diagrams.net"><diagram id="d" name="{name}"><mxGraphModel dx="1200" dy="900" grid="0" page="1" pageWidth="{self.w}" pageHeight="{self.h}" background="{self.background}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
                                           + "".join(self.xml) + "</root></mxGraphModel></diagram></mxfile>")
