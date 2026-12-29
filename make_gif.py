"""Record one day of the demo as figures/replay.gif and a still picture. Needs Chrome and the package websocket-client."""
import base64, io, json, os, subprocess, sys, time
import requests, websocket
from PIL import Image

DAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SIZE, WIDTH = (1200, 985), 780

if __name__ == "__main__":
    p = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--remote-debugging-port=9333", "--remote-allow-origins=*",
                          "--force-device-scale-factor=1.5", f"--window-size={SIZE[0]},{SIZE[1]}", f"file://{os.path.abspath('demo/index.html')}#t=0&day={DAY}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            time.sleep(0.5)
            try:
                tab = next(t for t in requests.get("http://127.0.0.1:9333/json", timeout=2).json() if t["type"] == "page")
                break
            except Exception:
                pass
        s = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=60)
        n = [0]

        def call(method, **k):
            n[0] += 1
            s.send(json.dumps(dict(id=n[0], method=method, params=k)))
            while True:
                m = json.loads(s.recv())
                if m.get("id") == n[0]:
                    return m.get("result", {})

        call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1.5, mobile=False)
        time.sleep(1.5)
        big = []
        for t in range(72):
            call("Runtime.evaluate", expression=f"set({t})")
            big.append(Image.open(io.BytesIO(base64.b64decode(call("Page.captureScreenshot", format="png")["data"]))).convert("RGB"))
    finally:
        p.terminate()
    big[33].save("figures/demo.png", optimize=True)
    h = round(big[0].height * WIDTH / big[0].width)
    small = [b.resize((WIDTH, h), Image.LANCZOS) for b in big]
    pal = Image.new("RGB", (WIDTH, h * 4))
    for i, t in enumerate((6, 24, 40, 60)):
        pal.paste(small[t], (0, i * h))
    keep = [255, 176, 32, 47, 211, 192, 229, 86, 107, 123, 224, 160, 79, 134, 198, 143, 180, 218, 23, 48, 74, 255, 255, 255, 140, 60, 75, 70, 125, 95]
    pal = pal.quantize(56, method=Image.Quantize.MEDIANCUT)
    pal.putpalette((pal.getpalette()[:56 * 3] + keep + [0, 0, 0] * 256)[:768])      # small coloured marks must not be lost
    out = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in small]
    out[0].save("figures/replay.gif", save_all=True, append_images=out[1:], duration=[170] * 71 + [1200], loop=0, optimize=True)
    print("figures/replay.gif", os.path.getsize("figures/replay.gif") // 1000, "kB")
